# Java reference cells of the Woodland Princess mirrors: why two collections disagree

Date: 2026-11-25 · Status: in progress
Git: megamek-gym `4a57ede` (tool code; the Java path of `tools/validation/outcome_parity.py` is
byte-identical from `f23e4a7` to `4a57ede`), megamek `81194c0c13` (main checkout) and `d395ccd52c`
(scratch worktree)

## Question

Scripted RL side (`outcome_parity.py` policy) against Java's real Princess, Woodland mirrors,
forced withdrawal off, 40-round cap, reused JVMs. Two collections of the same cells disagree:

| cell | stored `leg-rule-nowithdraw` (megamek `d395ccd52c`, 5 lanes, 13:01) | fresh (megamek `81194c0c13`, 4 lanes, 17:30–18:05) |
|---|---|---|
| Hunchback | 26.7 (150) | 43.3 / 34.7 (two batches of 150; pooled 39.0, z +2.6) |
| Preta | 12.7 (150) | 23.3 / 20.7 (pooled 22.0, z +2.4) |
| Trebuchet / Jenner / Locust / UrbanMech | 32.0 / 22.0 / 13.3 / 22.7 | 37.3 / 21.3 / 10.7 / 28.7 (z +1.0 / −0.1 / −0.7 / +1.2) |

What differs between the collections — a harness setting, JVM reuse, lane count / load, the
scripted policy's inputs, the seeds or start hexes, the megamek commit, or nothing (sampling) — and
which Java reference should every parity residual be read against?

## Read before collecting anything (from the stored records and logs)

- **Settings**: identical cell (board, units, start hexes (8,1) / (8,16), cap 40, ε 0.2, standoffs
  drawn per seed, forced withdrawal off, reused JVM). The fresh collection's wrapper builds the same
  cell dict `outcome_parity.py run` builds. Both JVM logs print the same Princess behaviour block
  (Forced Withdrawal false, every other value DEFAULT).
- **Policy inputs**: seeds 0–149 in both, so the same standoff per seed (53 / 50 / 47 games at 1 / 4 /
  7 hexes); the Java path of the tool (`JavaLane`, `policy_move`, `hex_distance`, `_hex_direction`,
  `JavaProcess`) is byte-identical between the tool commits used (`f23e4a7`, `354dde1`, `4a57ede`).
  The Java runs are unseeded, so the seed fixes only the policy's draws, not the dice.
- **Game-level**: same initiative share (RL moves second in 0.38–0.48 of rounds in both), same first
  observations (seed 0's first two Princess decisions and their top ranks are identical line for
  line in the two logs), same game length (±0.6 rounds), same weapon hits per round, same adjacency
  per game within 0.2 except Locust / UrbanMech (stored +0.4 / +0.5). Physical attacks per game are
  higher in the stored set in all six cells, none beyond 1.6 σ.
- **Logs**: no retry, `calculateMyTurn` failure or new error class in either; the same warning mix.
- **Environment**: `mmconf/`, `data/` and the build resources unchanged since March; the compiled
  classes in the main checkout date from 16:15 (the `81194c0c13` hook), so what was compiled at
  13:01 cannot be read back. The megamek source diff `d395ccd52c..81194c0c13` is an inject_state test
  hook never called in these games.

Across the six cells the stored-vs-fresh win shares give χ² ≈ 15 on 6 df (p ≈ 0.02), with the two
cells that motivated the question carrying most of it: weak evidence of a real difference, not
decisive.

## Hypothesis and prediction

Nothing that can still be reconstructed separates the collections: an exact replay of the stored
protocol (megamek `d395ccd52c` built in a scratch worktree, tool `f23e4a7`, 5 lanes, reused JVMs),
the current protocol (megamek `81194c0c13`, reused JVMs, 5 lanes) and fresh JVMs per game all agree
with each other and with the fresh collection; the stored set is a low draw (≈ 2.5 σ in two cells)
or came from an unrecorded transient state of the 13:01 build. Confidence: 60 % nothing
attributable; 25 % the build (reproduced by the `d395ccd52c` replay); 15 % JVM reuse.

## Decision rule (fixed before any collection)

Arms, Hunchback and Preta Woodland mirrors only, everything else the outcome-parity `princess`
cell:

- **R** (current protocol): main `../megamek` (`81194c0c13`), tool `4a57ede`, reused JVMs, 5 lanes,
  seeds 0–399 (400 games per cell).
- **B** (replay of the stored protocol): scratch megamek worktree at `d395ccd52c`, tool `f23e4a7`,
  reused JVMs, 5 lanes, seeds 0–299 (300 per cell).
- **F** (fresh JVM per game): main `../megamek`, tool `4a57ede`, `java_fresh_jvm`, 5 lanes,
  seeds 0–149 (150 per cell).
- Arms run in interleaved blocks (R / B / F alternating, ≤ 100 games per block) so that machine
  load, which another agent varies, is not confounded with the arm; load average logged per block.

Two-proportion z on the RL win share, per cell:

1. **Build**: |z(B − R)| ≥ 2.5 in a cell with B on the stored side → the megamek build / commit is the
   cause; bisect the one commit. |z(B − R)| < 2 in both cells → the commit is cleared at that
   resolution.
2. **JVM reuse**: |z(F − R)| ≥ 2.5 in a cell → reuse is still a harness fault and the reference is
   fresh JVMs. |z| < 2 in both → cleared.
3. **The stored set**: if every arm is consistent with the others (|z| < 2), pool them (with the
   fresh collection's 300 / 300 games). Pooled vs stored |z| ≥ 2.5 in either cell → the stored set is
   not reproducible under any protocol variable that can be reconstructed; it is retired as a
   reference (cause: unrecorded state of the 13:01 run, or a ~1-in-100 draw — said as such).
   |z| < 2.5 in both → within sampling; the stored games join the pool.
4. The **reference** is the protocol that survives 1–2 (expected: reused JVM at `81194c0c13`),
   with the pooled games of every consistent arm, ≥ 400 games per cell, and its resolution (±2 SE)
   stated. Anything between 2 and 2.5 is reported as unresolved, not rounded to a verdict.

## Setup

- Workstation, ≤ 5 JVM processes at a time; Java ports 26000–27999; main `../megamek` used, not
  edited or recompiled.
- Scratch (`scratchpad/javaref/`): megamek-gym worktrees at `4a57ede` and `f23e4a7`, megamek worktree
  at `d395ccd52c` (own build), a wrapper around `outcome_parity.JavaLane` / `run_java_seeds` that
  adds port, wall time and load average to each record.

## Runs

## Results

## Conclusion

## Next steps
