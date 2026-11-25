# The "getting up" piloting roll, and the last round of a Java game

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `a61cbcb`, megamek `17b785f961` (at start)

## Hypothesis

[The template cross-validation](2026-11-25-unit-template-crossval.md) found that the sim rolls
nothing when a prone unit stands, where Java rolls piloting and a failure is another fall; and that
the terminal observation of a Java game carries no units and no roll log, so the ammo-explosion
rule fixed in `01542f5` was argued from the round before rather than observed. The retrains are
held for the first. Two parts:

**A. Get-up roll.** Java traces first (failed and passed attempts, with and without MP left), then
the sim: the roll, the fall and everything Java does with it (damage, facing, pilot roll, heat per
attempt, the extra movement turn), for the RL unit and the sim's Princess; whether Java's Princess
weighs the failure chance; what a prone unit's legal moves are after a failed attempt.

**B. Terminal observation.** Add the final unit states and the last roll log to the VICTORY
observation; assert the ejection directly; explain the stripped-torso Hunchback duels that ended in
round 1.

Written before any get-up trace beyond the two rolls seen yesterday.

Predictions:

1. Java: a failed attempt costs the 2 MP and 1 heat, is a fall in place (damage tonnage / 10 round
   up in one 5-point group, new facing, pilot-damage roll), and the unit gets another movement turn
   while MP remains, in which it can try again. Princess ignores the failure chance in her path
   ranking (source: `getMovePathSuccessProbability` skips the roll) unless the roll is 10+.
2. Replays (eight checkpoints, 200 greedy games, as yesterday): no mirror cell moves more than
   the ±7 noise; games get longer by under a round. The asymmetric cell (Preta vs Hunchback, the
   Preta at TN 6 against the Hunchback's 5) moves against the Preta by 0–5 points.
3. B confirms the ejection: the terminal observation of `ammo_explosion_trace` shows a unit removed
   with its center torso intact, after a crit on the loaded bin. The round-1 ends of the first
   stripped-torso duels are the same event.

Decision rule:

- Every Java behavior the sim reproduces is asserted exactly against a trace; what the sim
  simplifies (the policy does not get a second decision inside a round) is stated in
  `docs/sim-status.md`.
- Replays as yesterday: a cell that moves more than ±7 is flagged superseded.
- If B contradicts `01542f5`, that rule is corrected (or reverted) before anything else and the
  report says so first.

## Setup

## Results

## Conclusion

## Next steps
