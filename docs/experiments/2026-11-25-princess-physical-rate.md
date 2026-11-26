# Princess's physical attacks and her one-leg stand, sim vs Java: decomposition and size

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `354dde1` (sim measured from a clean worktree at this commit), megamek `81194c0c13` (Java records: `d395ccd52c`)

## Hypothesis

Two BACKLOG rows filed by [the leg-rule removal](2026-11-25-leg-rule-removal.md):

- **(a) Physical-attack rate.** In every Woodland mirror of the outcome-parity reading (scripted RL
  side against Princess) the sim's Princess makes fewer physical attacks per game than Java's: 0.51
  (UrbanMech, 1.81 vs 3.52) to 0.90 (Hunchback) of Java's rate.
- **(b) One-leg stand.** The sim's Princess on one leg never stands (an exact rank tie Java breaks on
  `RankedPath.hashCode`, the sim on list order with "stay" first); Java's stood in 16 of 18 logged
  decisions.

Question: is (a) fewer rounds adjacent, fewer attacks declared when adjacent, or attacks Java allows
and the sim does not — and how many win points is each of (a) and (b) worth in the parity reading
(sim RL wins +1 to +14 points above Java against Princess after `92b0685`)?

First reading, from the stored records before anything is run (`runs/outcome_parity/leg-removal-after/`,
Java 150 / sim 600 games per cell; adjacent = post-movement distance 1, the per-round
`fire_range` column of the trace rows): **the sim is adjacent more often, not less** (Trebuchet 2.67
vs 1.76 rounds per game, UrbanMech 4.83 vs 3.75, every cell higher — the stand-off row's "fights
closer"), and **attacks per adjacent round are about half of Java's** (sim 0.38–0.66, Java 0.79–1.01).
So the shortfall is in the physical phase itself. Two parts are expected:

1. **Counting**: Java's roll log has one record per arm (`TWGameManager` logs `punch_left` /
   `punch_right` per `PunchAttackAction`; Princess's `PUNCH_BOTH` is two actions), the sim's
   `physical_results` one record for a double punch. Not a rule gap; corrected before anything else
   is read.
2. **Eligibility**: Java's punch is legal in the arm's arc, which follows the torso twist and covers
   the side arc (`PunchAttackAction.toHit` → `Compute.isInArc` on the arm location), the sim's
   `melee.can_punch` uses the forward arc of the leg facing. Predicted to be the main rule gap for
   arm-punching units after a twist. Others to check: kick arc, prone target elevation (the sim
   allows more there, row "Physical attacks on a prone target"), arms that fired.

Predicted: after the counting correction the per-adjacent-round rate is still ≥ 20 % below Java's in
at least four cells; the larger part is an eligibility rule; its win-point size is under 3 points in
every cell except possibly the UrbanMech (an AC/10 that runs dry; kicks finish it). (b) is worth
under 1 point in every cell (legged Princess games are a small share: she loses a leg in a minority
of games, and a stood-up one-legged unit still has 1 MP).

## Decision rule (fixed before any sim run)

Each cause is sized as the change in the sim's RL win share when the sim is given Java's behaviour
for that cause by a scratch patch (tool-level monkeypatch, no edit under `megamek_gym/`), 600 sim
games per Woodland mirror on the same seeds as the unpatched arm (paired by seed), scripted policy
of `tools/validation/outcome_parity.py`.

- **Pre-retrain fix**: a cause that is a contained rule gap (a named Java rule the sim does not have
  or has differently, a fix in one or two sim functions) **and** moves the RL win share by
  **≥ 3 win points toward Java in at least one cell with paired |z| ≥ 2**.
- **Row, not a fix**: a contained cause below that size; any diffuse cause (Princess's path choice,
  stand-off) whatever its size — it belongs with the stand-off row.
- (b) is sized the same way (stand on an exact tie instead of stay) and judged by the same threshold;
  it is a Princess decision rule, so even above threshold it goes to the user as a decision, with the
  size.
- Causes are not chased below the threshold; they are listed.

## Setup

- Workstation, ≤ 4 processes; Java on ports 18000+; main `../megamek` used, not edited.
- Sim: clean worktree at `354dde1` (scratchpad), the main checkout's interpreter.
- Scratch scripts (scratchpad, not committed): a reader over the stored records; an instrumented sim
  runner (per adjacent round: Princess state, eligibility per limb, attack chosen); a Java lane
  runner reusing `outcome_parity.JavaLane` with per-round physical-attack records.

## Runs

## Results

## Conclusion

## Next steps
