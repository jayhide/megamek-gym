# Outcome parity: whole games, sim against Java, same scripted policy

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym: the commit that adds this entry (sim rules = `367da2a`; hash in Runs), megamek `adf8f69edb`

## Hypothesis

Every sim-vs-Java check in the repo compares one mechanism in one arranged situation (a patrol
trace, an injected state, a pristine template). In the last day targeted comparisons of that kind
found more than a dozen rule errors the suite had passed over, several of them deciding games
([empty bin](2026-11-24-empty-bin-crossval.md), [Preta heat sinks](2026-11-24-preta-double-heat-sinks.md),
[templates](2026-11-25-unit-template-crossval.md), [get-up roll](2026-11-25-get-up-roll.md)). Each was
found by someone looking at that mechanism. Nothing measures what the project depends on: that a
win rate measured in the sim is the win rate the same play would have in MegaMek.

A game-distribution comparison did exist: `tests/sim_validation/test_statistical.py`, removed in
`c7f1223` (2026-04-04) with the other stochastic tests. It played 10 + 10 random-move Trebuchet
games and compared mean rounds, outcome shares and damage inside 30–40 % tolerance windows. Random
movement seldom brings the units to grips, ten games resolve nothing smaller than a 40-point gap,
and it compared totals with no breakdown of how games end; it could not have seen any of the errors
above, and it has not run since April.

**The instrument** (`tools/validation/outcome_parity.py`): play whole games on both backends with the
same units, board, deployment and the same scripted movement policy, and compare the distributions
of outcome, ending class, length and a panel of per-game quantities (damage each way, falls, heat,
shutdowns, ammo spent, crits, legs lost, firing range).

- *Policy* (identical code on both sides, decided from hex / facing / mode / MP only so that it
  does not depend on how a backend orders or duplicates paths): hold a range of 1, 4 or 7 hexes from
  the enemy (drawn per game), facing it; 20 % of moves go to a uniformly random reachable hex; on
  foot before jumping, fewest MP; a prone unit always tries to stand. Three range bands and the
  random moves spread the games over brawling, medium range, LRM range, water, hills, running and
  jumping.
- *Why not a trained checkpoint*: the Java Gymnasium env ends an episode itself when the RL unit is
  prone with a leg gone (`env.py` early termination), builds none of the reach / predicted-reply
  channels the current policies read, and delivers its observation at a different moment of the
  round (below). A scripted policy over the raw observation is the same function on both sides; a
  checkpoint is not. (A checkpoint arm is a follow-up, not part of this reading.)
- *Arms*: `princess` — the training configuration, scripted RL side against Princess (sim port /
  Java bot); `dual` — both sides scripted (Java `opponentType=rl`; in the sim the opponent's mover
  is replaced and its kicks switched off, by the tool, on the `Game` instance). The dual arm has no
  Princess movement, no forced withdrawal, no honor rule and no melee on either backend: what is
  left is the rules engine and the shared fire control. Both arms fire with Princess's fire control
  (`firingStrategy=princess` / `select_weapons_under_heat`).
- *Cells*: the six sim units in mirrors, Woodland, fixed deployment (8,1) / (8,16), 40-round cap:
  12 cells. Java 400 games per cell, sim 2,000 per cell and variant.
- *Sim variants* (tool-level patches, nothing under `megamek_gym/sim/` changes):
  `order-sim_leg-on` is the sim as it trains. `order-java` lets the policy decide after the
  opponent's move in rounds where the opponent moves first, as it does against Java (found while
  building the tool: the sim hands out its observation before the opponent moves, whoever won
  initiative; Java asks for the move on the RL unit's turn). `leg-off` removes the sim's "prone with
  a destroyed leg ends the game" rule.

**Power.** With 400 Java and 2,000 sim games the standard error of a share near 50 % is 2.7 points,
so a single cell sees an outcome gap of about 7 points at the 99 % level, and an ending class with a
5 % base rate one of about 3 points. A shift common to the six units is visible at about 3 points
(2,400 Java games per arm). Gaps of a few points in one cell need about 2,000 Java games there;
that is the grid's remaining cost if the first reading asks for it.

**Rule for "agrees"** (fixed before any game of the reading is played): a cell agrees when none of
the following is flagged between the sim as it trains and Java —

1. a WIN, LOSS or DRAW share differing by at least 3 points with |z| ≥ 2.58;
2. an ending class (outcome × how the loser left the game, or the round cap) differing by at least
   3 points of games with |z| ≥ 2.58;
3. any of the 27 per-game scalars with |z| ≥ 3.29 (Welch).

**Calibration: what it must see.** If the instrument does not flag these it is not sensitive enough:

- forced withdrawal: `retreat` endings in Java's `princess` arm, none in the sim, none in `dual`;
- the leg-loss game end: `leg_prone` / `both_legs` endings in the sim, none in Java, both arms;
- pilot damage: `pilot` endings and pilot hits in Java only;
- the Jenner's fire control (sim over-fires): heat rows flagged for the Jenner in both arms.

**Predictions.** Every `princess` cell disagrees (withdrawal, leg rule). Every `dual` cell
disagrees as the sim trains (leg rule, observation order) and the two switches remove most of it
for the Trebuchet, Hunchback, Preta and UrbanMech; the Jenner and Locust stay flagged on heat (fire
control) and on falls (piloting targets of damaged units). The open question, and the reading's
main output, is what is left flagged in `dual` with both switches on that none of the known gaps
explains.

**Attribution.** Per cell the gap is split by ending class in games per hundred. Classes that exist
on one side only size their rule directly (retreat; leg endings; pilot). Java outcomes are also
relabelled under the sim's leg rule (the first snapshot with a leg gone decides the game), and the
`princess` arm is re-read on the Java games that did not end in a retreat. The residual is reported
per unit: flags that remain in `dual` under `order-java_leg-off` (rules and fire control), and what
`princess` adds beyond `dual` (Princess's movement, melee, withdrawal).

## Setup

- Tool: `tools/validation/outcome_parity.py` (`run` collects, `report` compares; Java records are
  kept per seed and reused, so a sim-only rerun after a rule change takes seconds per cell).
- Tests: `tests/test_outcome_parity.py`.
- Venue: workstation, 12 persistent JVMs on ports 25000+, clean worktree at the commit above.
- Sim switches are monkeypatches made by the tool; no sim or Java game behaviour is changed.

## Runs

## Results

## Conclusion

## Next steps
