# Princess's physical-attack choice and to-hit, ported from Java

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym branch `melee-choice` off `b553e35`; megamek `81194c0c13` + scratch hook
`scratch/melee-dump` (scratch worktree, main `../megamek` not touched)

## Question

An independent review of `megamek_gym/sim/melee.py` found three mismatches with Java: (1) Princess's
choice of physical attack (`melee.select_best_physical` vs `PhysicalCalculator.getBestPhysicalAttack`:
kick-miss and target-fall terms, `punchThroughMod`, evaluation order and ties, the double punch's
damage, the odds table, punches with an arm without a lower actuator, the punch arc on the torso
facing); (2) the small cockpit's +1 on kick / punch to-hit, which Java does not add; (3) a kick at a
standing target one level down, on Java's punch table. Port all three, pinned on Java decision by
decision, then read what they change in whole games.

## Hypothesis and prediction

- The port is decided by an exact per-decision test against Java (legality, to-hit, table, damage,
  choice, score), not by the reading.
- Prediction for the whole-game reading: Princess already attacks in nearly every adjacent round
  (the class of attack — kick / punch / none — agreed with Java's in 293 of the first 302 fixture
  decisions before the port), so the **attack share per adjacent round moves < 0.03** per cell.
  What moves is the to-hit: the Preta's −1 (no small cockpit) raises its kick hit rate, so its
  **physical damage per game rises** (≈ +10 %); the woods term found with the fixture (+1 / +2 at a
  target in woods, absent from the sim) lowers it for the other units (a few %). RL win share moves
  ≤ 2 points per cell, Preta down.

## Decision rule (fixed before the whole-game reading)

Six Woodland mirrors, scripted RL policy vs Princess (`outcome_parity.py` `princess` cell, sim-only),
600 games per cell on seeds 0–599, before (`b553e35`) and after (the branch head) from clean
worktrees, paired by seed. Java: the physical-rate entry's per-observation Java records (150 games
per cell, 300 Hunchback / Preta; megamek `81194c0c13`). Measured per cell: limb attacks per
adjacent round, physical damage per game (Princess's kicks and punches), hit rate, RL win share.

- **Closes toward Java**: physical damage per game moves toward Java's in at least 4 of 6 cells and
  away by more than 10 % in none.
- **Mixed**: some cells toward, some away by > 10 % → report per cell; the port stands (it is Java's
  rule), the residual goes to a follow-up row.
- **No change**: every cell within 5 %.

## Setup

- Workstation, ≤ 3 processes; Java ports 36000–36030.
- Java fixture: `tools/validation/princess_melee_states.py`, 30 games per Woodland mirror, 3 lanes.

## Results

(pending)
