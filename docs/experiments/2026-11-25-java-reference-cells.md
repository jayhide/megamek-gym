# Java reference cells of the Woodland Princess mirrors: why two collections disagree

> **Bottom line** — *Java reference cells of the Woodland Princess mirrors* · kind `validation` · verdict `measured`
> **Q:** Why did two Java collections of the Hunchback and Preta Woodland mirrors disagree by 10-17 points?
> **A:** Sampling: every arm agrees (z within 1.4); build, JVM reuse and lanes cleared. Pooled 1,300-game reference: Hunchback 34.6 +-2.6, Preta 19.0 +-2.2; the sim then read Preta +10.5, Hunchback -2.8.

Date: 2026-11-25 · Status: concluded 2026-11-25 — **nothing differs but sampling: a replay of the stored protocol (megamek `d395ccd52c` rebuilt, tool `f23e4a7`, 5 lanes), the current protocol and fresh JVMs per game agree with each other (|z| ≤ 1.4) and land between the two earlier readings; the stored set was a low draw and the first fresh batch a high one. Reference = all 1,300 games per cell pooled: Hunchback 34.6 ± 2.6, Preta 19.0 ± 2.2 (±2 SE), reused JVMs at `81194c0c13` the protocol**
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

`scratchpad/javaref/data/{R,B,F}__{hunchback,preta}.jsonl` (not kept in `runs/`), 19:00–20:15,
18 interleaved blocks (R, B, F alternating per cell), 5 lanes, ports 26000–26179, 0 errors. One
block (R Preta seeds 100–199) lost all five JVMs at the same instant (19:20:18, no error in their logs:
killed from outside, probably another agent's cleanup); the five games were replayed by the tool's
retry, as always (a failed game is never counted). Load average per block 6.5–23 (the other agent's
sim suites); F blocks ran at the highest load.

## Results

RL win share (n), two-proportion z:

| set | protocol | Hunchback | Preta |
|---|---|---|---|
| stored `leg-rule-nowithdraw` | `d395ccd52c`, reused, 5 lanes, 13:01 | 26.7 (150) | 12.7 (150) |
| fresh batch 1 (physical-rate entry) | `81194c0c13`, reused, 4 lanes | 43.3 (150) | 23.3 (150) |
| fresh batch 2 | same | 34.7 (150) | 20.7 (150) |
| **R** | `81194c0c13`, reused, 5 lanes | 35.8 (400) | 17.0 (400) |
| **B** (stored protocol replayed) | `d395ccd52c` rebuilt, tool `f23e4a7`, reused, 5 lanes | 34.0 (300) | 20.3 (300) |
| **F** | `81194c0c13`, fresh JVM per game, 5 lanes | 32.0 (150) | 22.0 (150) |
| z(B − R) / z(F − R) | | −0.5 / −0.8 | +1.1 / +1.4 |
| all new (1,150) vs stored | | 35.7, z +2.2 | 19.8, z +2.1 |

- Per block (100 games): R Hunchback 41 / 36 / 31 / 35, Preta 17 / 15 / 16 / 20; B Hunchback 36 / 31 /
  35, Preta 23 / 20 / 18; no trend with load. Per lane and by game position in the JVM (1st, 2nd, 3rd,
  4th+) nothing outside binomial spread (the smallest groups, 15–25 games, scatter 4–40 %).
- Draws, game length (±0.6 rounds) and physical attacks per game (Hunchback 1.21–1.28 in every new
  arm against the stored 1.47; Preta 5.97–6.24 against 6.13) agree among the new arms.
- **Build**: the main checkout's compiled classes are byte-identical to the clean `d395ccd52c` build
  except the four classes holding the `81194c0c13` hook (`RLBotClient`, `RLGameRunner` and its two
  inner classes), and the B replay matches R: the commit is cleared (±2 SE of the B − R difference:
  ±7 points Hunchback, ±6 Preta).
- **JVM reuse**: F matches R (±2 SE of the difference ±9 / ±8 points): cleared, as in the reused-JVM
  entry after `98da86c89a`.
- **Lane count / load**: 4 against 5 lanes and load 6–23 change nothing visible (block and lane
  spreads are binomial). Not tested at one lane.
- **The stored set** (decision rule 3): pooled-new vs stored z = +2.2 / +2.1, under the 2.5 bar in
  both cells, so the stored games are a low draw and join the pool. The first fresh batch (Hunchback
  43.3) was the opposite tail: the gap the question started from (16.6 points) was two tails of the
  same distribution. Said plainly: 2.1–2.2 σ in two cells chosen *because* they disagreed is what
  selection gives; across six cells the stored-vs-fresh χ² was p ≈ 0.02 before this collection, and
  the new arms sit between the two readings in both cells.

### The reference, and the sim at master against it

Java = every game of the cell pooled (stored + both fresh batches + R + B + F; 1,300 for Hunchback /
Preta, 300 for the other four), ±2 SE. Sim = carried over, `runs/outcome_parity/tiebreak-after/`
(sim `33eb912`, identical to master `9356a89` under `megamek_gym/`; 600 games; 2026-11-25 18:37) —
before the own-kick-credit fix and the further Princess change in flight.

| cell | Java RL win % (n) | sim `33eb912` | gap | z |
|---|---|---|---|---|
| Trebuchet | 34.7 ± 5.5 (300) | 48.2 | +13.5 | +3.9 |
| Hunchback | 34.6 ± 2.6 (1,300) | 31.8 | −2.8 | −1.2 |
| Preta | 19.0 ± 2.2 (1,300) | 29.5 | +10.5 | +4.9 |
| Jenner | 21.7 ± 4.8 (300) | 31.3 | +9.7 | +3.2 |
| Locust | 12.0 ± 3.8 (300) | 26.2 | +14.2 | +5.5 |
| UrbanMech | 25.7 ± 5.0 (300) | 24.8 | −0.8 | −0.3 |

The Preta residual is +10.5 (between the +13.7 / +6.3 of the two earlier readings); the own-kick
credit fix sized at −4.2 there leaves about +6. Trebuchet, Jenner and Locust are read on 300 Java
games each.

## Conclusion

1. **Attribution: nothing but sampling.** Harness settings, policy inputs, seeds and start hexes were
   identical by construction and by record; the megamek commit (rebuilt and replayed), JVM reuse and
   lane count / load are each cleared at ±6–9 points; the replay of the stored protocol does not
   reproduce the stored numbers. The two collections were low and high draws.
2. **Reference**: the pooled 1,300 games per cell (Hunchback 34.6, Preta 19.0; ±2.6 / ±2.2), and
   for future collections the default protocol (reused JVMs through the persistent reset at megamek
   ≥ `98da86c89a`, any lane count up to 5) — no fresh-JVM requirement.
3. **Lesson for the parity reading**: 150 Java games per cell resolve ±7 points (2 SE) on a single
   reading and ±10 on a difference between two readings; residuals of that size were being read off
   one collection. The other four cells still rest on 300 games.
4. **Prediction**: right (nothing attributable); the build (25 %) and JVM reuse (15 %) are both out.

## Next steps

- Grow the Trebuchet / Jenner / Locust / UrbanMech Java cells to ≥ 1,000 games each the same way
  (reused JVMs, 5 lanes, ~10 min per 400 games) before reading their residuals; BACKLOG row.
- Pool Java records across collections in `outcome_parity.py` (today a cell's file is one collection,
  reused whatever its settings — the existing settings-in-the-record row covers the key; pooling by
  matching settings would follow from it).

## Addendum 2026-11-25 (evening): the other four cells grown to 1,000 games

Same protocol as arm R (main `../megamek` `81194c0c13`, reused JVMs through the persistent reset,
forced withdrawal off), tool at megamek-gym `2d9854d` (Java path byte-identical to `4a57ede`; the
block runner also captured Princess's decision states for `2026-11-25-princess-path-scores.md`), 3
lanes, ports 30000–30279, seeds 150–849 in 100-seed blocks, units interleaved, 19:52–22:00. 2,800
games, 0 errors, 3 bridge-closed retries (replayed, never counted). Records:
session scratchpad `pscore/javagrow/data/R__<unit>.jsonl` (not in `runs/`).

| cell | earlier 300 | new 700 (z vs earlier) | per block of 100 | **pooled, ±2 SE** | sim `33eb912` (600) gap | sim `8360144` (2,000) gap |
|---|---|---|---|---|---|---|
| Trebuchet | 34.7 | 39.9 (+1.5) | 40 43 43 35 41 42 35 | **38.3 ± 3.1** (1,000) | 48.2, +9.9 (z +3.9) | 40.1, +1.8 (z +1.0) |
| Jenner | 21.7 | 22.1 (+0.2) | 22 22 30 15 22 25 19 | **22.0 ± 2.6** (1,000) | 31.3, +9.3 (z +4.1) | 25.2, +3.2 (z +2.0) |
| Locust | 12.0 | 12.0 (0.0) | 11 11 15 11 13 12 11 | **12.0 ± 2.1** (1,000) | 26.2, +14.2 (z +6.9) | 19.4, +7.4 (z +5.5) |
| UrbanMech | 25.7 | 29.1 (+1.1) | 19 32 30 35 27 31 30 | **28.1 ± 2.8** (1,000) | 24.8, −3.3 (z −1.4) | 25.4, −2.7 (z −1.5) |
| Hunchback | — | — | — | 34.6 ± 2.6 (1,300) | 31.8, −2.8 | 31.4, −3.3 (z −1.9) |
| Preta | — | — | — | 19.0 ± 2.2 (1,300) | 29.5, +10.5 | 25.5, +6.5 (z +4.4) |

RL win share of the scripted policy, %. The new games agree with the earlier 300 in every cell
(|z| ≤ 1.5); block spread is binomial. Draws pooled: 4.0 / 2.3 / 1.2 / 13.7 %. Sim `8360144` is master
after the physical-terms port (`7d161bc`) and before the hexes-moved fix (`eb5714a`), measured in a
clean worktree; with it the over-read is down to Preta +6.5 and Locust +7.4 (z > 4), Jenner +3.2,
Trebuchet within noise. Every cell now rests on ≥ 1,000 Java games (±2–3 points at 2 SE).
