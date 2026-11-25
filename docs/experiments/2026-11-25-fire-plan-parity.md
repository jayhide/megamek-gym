# Fire control parity: which weapons fire, with which twist and arm flip, sim vs Java

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `6f72a16` (start), megamek `adf8f69edb` (start)

## Hypothesis

The sim's automatic weapon selection (`firing.select_weapons_under_heat`, then one torso twist
picked by `resolve_firing._find_best_twist`) is used by the RL unit and by the sim Princess in
every firing phase. It is one greedy pass on raw damage per heat under Java's heat budget
(`c8b120e`). Java's `FireControl.getBestFiringPlan` instead, per torso facing (0, +1, −1): builds the
full plan and, for a unit that can flip its arms, the arms-flipped full plan, keeps the one with the
higher utility, builds the best plan for every heat level from it (a knapsack on utility) and picks
the heat level with the highest utility; utility = expected damage (hit probability × damage) + 10 ×
expected criticals + 50 × kill probability, scaled by the target's damage potential, − 30 × share of
target HP when that share is ≥ 0.5, − 5 per point of heat over capacity − heat + 5.

**Question.** Can the sim choose the same plan as Java in every firing phase, for all six units,
hot and cold?

**Instrument (built first).** The RL bridge reports the plan Princess's fire control sent for each
RL-client unit (`firing_report.fire_plan`: target, signed twist, arm flip, weapons in firing order;
read from the action vector) plus the fire-control inputs at firing time (armor / internals of both
units, heat capacity, `can_flip_arms`). Dual-bot Java games with `firing_strategy="princess"`, both
units moving on a seeded random walk to hexes 1–9 from the enemy with line of sight (facing the
enemy, or any facing so that the enemy also sits to the side and rear), with heat re-injected every
round at 0 / 6 / 10 / 14 and, in a third of the games, a destroyed weapon or a nearly dry bin. The
validator rebuilds both sim units at the firing phase and asserts the sim's plan equals Java's:
**target, twist, flip, and the set of weapons** (firing order reported separately). A phase is
"heat-stressed" when the full plan's heat exceeds capacity − heat + 5.

**Predictions (written before the first comparison run), sim as of `6f72a16`:**

| Unit | Predicted share of phases with a different plan | Mechanism expected to account for it |
|---|---|---|
| Jenner | 35–50 % of heat-stressed phases; 10–20 % of all | arms-flipped full plan as the base of the heat-limited plan (SRM alone); enemy in the rear wedge |
| Locust | 10–20 % of all (any-facing games), ~0 % facing the enemy | arm flip only (machine guns are heatless; the laser never binds below heat 12) |
| UrbanMech | 10–20 % of all, **all of them twist / flip state, none a different weapon set** | the sim's ±2 twist stands in for the flip; Java twists ±1 and flips |
| Hunchback | 5–10 % of heat-stressed phases | knapsack on expected damage vs greedy damage / heat; the "5 per point over" rule applied to the marginal weapon instead of the whole plan |
| Preta | 10–15 % of heat-stressed phases | same (two weapons: 10 and 5 heat) |
| Trebuchet | 10–20 % of heat-stressed phases | same, plus SRM expected damage (Java: the 7-roll cluster row, 4 of 6 missiles; the sim: all six) |

Across units a further few percent from twist tie-breaking (Java keeps the untwisted plan unless a
twist is strictly better, then tries +1 before −1) and, on badly damaged targets, from the critical /
kill / overkill terms the greedy pass does not have.

**Decision rule.** For each unit: *confirmed* = zero plan mismatches (target, twist, flip, weapon
set) over the measurement set after the port, with the exact test in the suite. Anything else is
reported per unit as the residual rate with the Java term that causes it, behind a strict `xfail`;
no tolerance is added to make a test pass. The Jenner is released for training only if its residual
is zero **and** the frozen-policy replay's heat profile (rounds at heat ≥ 10, shutdowns, cook-offs)
returns to the level before `c8b120e`.

**Sizing (after the port).** The frozen-checkpoint replays of the earlier entries (200 greedy
games, seed 1, clean worktree at a named commit): the six Woodland mirrors and Preta vs Hunchback
reach 9501, before vs after, with rounds at heat ≥ 5 / 10 / 14, shutdowns and cook-offs.
Prediction: Jenner mirror back toward 143 / 57 / 0 (heat ≥ 10 rounds under 20); Locust within ±3
points; UrbanMech, Hunchback, Preta, Trebuchet within ±4 points (the selector decides every unit's
damage rate, so no cell is assumed unchanged).

## Setup

- Workstation only; JVMs on ports 27000+. The box keeps training on sim `367da2a` and none of this
  is deployed there until that queue is closed out.
- Baseline: sim at `6f72a16` (selection code unchanged since `c8b120e`).

## Results

## Conclusion

## Next steps
