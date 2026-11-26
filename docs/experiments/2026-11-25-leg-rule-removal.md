# Removing the sim's two leg game-end rules: a legged unit plays on, as in Java

Date: 2026-11-25 · Status: in progress
Git: megamek-gym `9bb8f5a` (start), megamek `d395ccd52c` (start)

## Hypothesis

[The leg-rule entry](2026-11-25-leg-rule.md) settled the decision: with forced withdrawal off, Java's
Princess finishes a legged unit within a median 1–2 rounds in every mirror, so the sim stops ending
the game for a unit that is prone with a destroyed leg (`Game._is_unit_dead`) and stops destroying a
unit that has lost both legs (`firing._destroy_location`). What a legged unit can then do has never
been compared with Java. This entry pins it on Java fixtures before the rule goes, then reads the
outcome-parity cells again.

What Java is predicted to do (source read before any trace: `BipedMek.getWalkMP`,
`BipedMek.addEntityBonuses`, `Entity.getBasePilotingRoll`, `KickAttackAction.toHit`):

1. **One leg destroyed, prone**: walk 1 / run 2; legal moves are "stay prone" and "stand up in
   place" (2 MP, a run) with any facing — nothing that leaves the hex. The getting-up roll is piloting
   + 5 for the missing leg (a Hunchback: 10), with no modifier for that leg's actuators.
2. **Both legs destroyed**: walk 0 / run 0, the only legal move is to stay; every piloting roll is an
   automatic failure (`getBasePilotingRoll`: "Both legs destroyed").
3. **A one-legged unit standing** cannot kick ("Leg missing"); a prone one fires as any prone unit
   (the sim's prone fire-control rules, unchanged); every piloting roll it makes (20+ damage, a kick
   against it, water) carries the +5.
4. Princess with her own leg gone keeps trying to stand at any target number (source: her path
   ranker ignores the getting-up roll, `test_get_up_roll.py::TestPrincessTriesToStand`).

Sim changes (the BACKLOG row's plan): the two rules out; the destroyed-leg +5 / both-legs automatic
failure in the one base piloting roll (`Game.piloting_target`, which `PsrMixin._roll_psr` and
`movement.py` will both use — today `_roll_psr` adds +1 per gyro hit and nothing for leg actuators);
the Java backend's own early termination (`megamek_gym/env.py`, prone with a leg gone) removed;
`outcome_parity.py --sim-leg-end` and the `leg_prone` / `both_legs` endings retired.

**Outcome parity, predicted.** Sim-only rerun against the withdrawal-off Java records
(`runs/outcome_parity/leg-rule-nowithdraw/`, 150 Java games per cell), sim before (`9bb8f5a`) and
after on the same seeds, 600 sim games per cell. The leg end stopped 18–67 % of sim games but was
worth only 0–5 win points in the parity entry's attribution, so: no cell's RL win share moves more
than 6 points from before to after; games get longer by under 2 rounds on average. And the property
that justified the decision must hold in the sim too:

**Decision rule** (fixed before the rerun is read). The sim's Princess "finishes promptly" if, over the
sim games in which the RL unit loses a leg and the game goes on, for every unit: median rounds from the
leg loss to the end ≤ 6 **and** ≤ 10 % of those games at the cap (the bounds Java passed). A unit that
fails either bound is a sim-vs-Java gap in what happens to a legged unit: reported with its cause, and
a BACKLOG row, not a reason to keep the rule. Any Java-fixture fact that differs from the sim is fixed
before the rerun if it is part of the leg rule, and otherwise becomes a BACKLOG row.

## Setup

- Workstation, JVMs on ports 12000+, no training.
- Java fixtures: dual-bot games with a destroyed leg (how it is put into the game: below).
- Parity: `tools/validation/outcome_parity.py run --backends sim --arms princess` into a copy of the
  withdrawal-off records; before-arm from a clean worktree at `9bb8f5a`, after-arm from a clean
  worktree at the commit that removes the rules. Leg follow-up: `tools/analysis/leg_loss_followup.py`.

## Runs

## Results

## Conclusion

## Next steps
