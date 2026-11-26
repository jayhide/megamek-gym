# Princess-arm heat gap, decomposed: movement vs weapon heat, sim vs Java

Date: 2026-11-25 · Status: running
Git: megamek-gym `ebeb31a` (clean worktree), megamek `d395ccd52c` + scratch heat-phase logging
(own worktree, branch `scratch/pheat`, uncommitted to megamek master)

## Question

The Jenner whole-game comparison (`2026-11-25-jenner-heat-whole-games.md`) matched sim and Java
heat bin for bin with both Jenners scripted (dual arm), but not against the real Princess
(princess arm): the scripted RL Jenner starts 45.1 % of rounds at heat ≥ 6 in the sim against
35.8 % in Java, while Princess's own Jenner is the hotter one in Java (heat ≥ 10 9.9 / 4.7 %,
shutdowns 7.5 / 1.0 per 100 games). What does the sim's Princess do differently from Java's
real Princess, per round — how she moves (mode, MP, hexes, range and facing at the end) and what
she fires (weapons, heat) — and is the difference a rule the sim ports wrongly, a setting of the
real Princess the port lacks, or the Java harness?

Deliverable: the decomposition (movement heat vs weapon heat, per side, per backend), the first
same-state disagreement if one can be constructed, its Java source reference, and a size. No fix.

## Setup

- Instrument: the Jenner entry's scratch runner, extended (session scratchpad `pheat/`):
  `tools/validation/outcome_parity.py` from a clean megamek-gym worktree at `ebeb31a`, Jenner
  mirror, Woodland, fixed starts (8,1) / (8,16), 40 rounds, scripted RL policy (stand-off 1 / 4 / 7
  per game, ε = 0.2), the opponent Princess (forced withdrawal off on both backends), both sides'
  fire chosen by Princess's fire control.
- New per-round records, both sides:
  - Java: a scratch hook at the top of `HeatResolver.resolveHeat()` logs per entity the heat
    before the phase, `heatBuildup` (movement + weapon heat accumulated this round), the heat of
    the weapons with `isUsedThisRound()`, their count, `entity.moved`, `mpUsed`,
    `delta_distance`, hex, facing and torso facing, written into the roll log
    (`heat_breakdown`). Movement heat = buildup − weapon heat.
  - Sim: the round log's `post_movement` snapshot (movement type, MP used, hexes moved, hex,
    facing) and each side's firing result (`heat_generated`, weapons fired), plus heat before
    the heat phase.
- Java 400 games (4 lanes, ports 20000+), sim 2,000 games (seeds 0–1999). Both measured fresh.

Metrics per unit-round played through its heat phase (rounds ending in a kill excluded on both
backends): mean movement heat M, mean weapon heat W, G = M + W; shares of the movement modes
(stand / walk / run / jump), mean hexes moved, mean weapons fired; range at firing. Standard
errors clustered by game.

## Hypothesis and prediction

The dual arm matched, so the RL side's own rules and fire control are right; what Princess does
decides the RL gap. Guess: Java's Princess jumps more (the Jenner jumps 5; jump heat 5 against
run heat 2, +1 TMM against the RL side), which would make her hotter in Java through movement
heat, and a harder target, so the RL side's fire control fires less in Java (weapon heat).

Predicted:
- RL side: the sim−Java gap in G is mostly weapon heat (|ΔW| ≥ 2 |ΔM|), sim higher.
- Princess side: Java's G is higher; the larger part is movement heat, with Java's jump share at
  least 10 points above the sim's.

## Decision rule (committed before any result)

Per side, a component (M or W) **carries** that side's gap when its sim−Java difference has the
sign of ΔG, |z| ≥ 3 and makes up ≥ 50 % of ΔG.

- **Movement carries the Princess side** → compare her mode / MP / hex distributions by range bin
  and look for the first state where the sim's path ranker and the real Princess pick different
  modes (Java's `[rl-princess-debug]` line and the trace against `princess.score_move` on the same
  state); cite the Java source of the difference.
- **Weapon heat carries the Princess side** → recompute the port's fire plan
  (`firing.best_firing_plan`) on Java's firing-phase states from the real Princess's turns and
  compare with what she fired; a disagreement on the same state is a fire-control difference
  between the real Princess and the port (or the fire proxy it was validated against); cite it.
- **Weapon heat carries the RL side** with no RL-side rule difference (the dual arm matched) → the
  RL gap is attributed to what Princess presents (range, her movement / TMM, facing); report the
  conditional reading (RL weapon heat by range bin and by Princess's movement mode).
- **Neither component carries a side** (both below 50 %, or |z| < 3) → report the split as is,
  inconclusive for that side; no further arm.

Stop at the first reading that splits both sides and names the largest cause with a reproduction
or a source reference. Second-order causes are listed, not chased.

## Results

(pending)
