# Locust Downtown: does the sim's Princess play the cell the way Java's does?

Date: 2026-11-28 · Status: in-progress
Git: megamek-gym entry on master; measured on sim `a210803` (clean worktree, post-herding); megamek `ce1c938d5f` (main checkout, compiled classes newer than every source file, not edited)

## Question

BACKLOG "Locust Downtown stall: is it the sim's Princess?". The retrained Locust Downtown cell
(sim `632bfc5`, [scoreboard retrain](2026-11-25-scoreboard-retrain.md)) scores 25.3 % greedy with
69 % draws (old column 76.4); replays show the units meet, then neither finishes. Princess's
Downtown play for fast units has no Java fixture. On the Locust LCT-1V mirror on Downtown, do whole
games on the sim (post-herding master `a210803`) end the way Java's do under the same scripted
policy, in particular the share of games where the units meet and then stall to a draw?

Context carried over (not measured here): on the Woodland Locust mirror the same instrument reads
sim 10.6 / 1.5 / 87.9 W / D / L against Java 12.0 % wins (1,000 games), gap −1.4, z −1.0
([herding entry](2026-11-26-princess-herding.md) C).

## Instrument and cell

`tools/validation/outcome_parity.py`, `princess` arm (scripted RL side holding 1 / 4 / 7 hexes per
game, ε 0.2; the opponent is the sim's Princess port / Java's Princess; forced withdrawal off on
both; 40-round cap), board `Map Set 6/16x17 City (Downtown)`, Locust vs Locust. No tool change.

The trained cell deploys at random in the north (RL) / south (opponent) strips, the south strip
without the passive starts (11,16) (13,16). The tool takes one start pair per cell, so the cell is
played at four start pairs, each a separate `--out` directory: the tool's default (8,1) / (8,16)
and three pairs drawn from the training zones (`random.Random(20261128)`): (13,0) / (5,15),
(4,1) / (3,16), (11,1) / (10,15). Pooled over the four pairs (equal weight) for the decision;
per pair for heterogeneity only.

- Java: 300 games per pair (1,200), seeds 0–299, reused JVMs (the persistent reset, the protocol
  since megamek `98da86c89a`), 8 lanes, ports 16000+.
- Sim: 1,000 games per pair (4,000), seeds 0–999, 8 workers, compiled pathfinder.

Power: for a share near 20 %, SE of the pooled gap ≈ sqrt(0.16/1200 + 0.16/4000) = 1.3 points;
a 5-point gap is |z| ≈ 3.8.

## Definitions (fixed before any game is read)

From each record's per-round firing-phase distance (`fire_range`) and per-round trace (positions
and hit points at the RL unit's turn, the same moment on both backends since the observation-order
fix):

- **met**: firing-phase distance ≤ 3 in some round (machine-gun range).
- **met-and-stalled draw**: `DRAW:round_cap` and met. **Never-met draw**: `DRAW:round_cap`, not met.
- **contact round**: firing-phase distance ≤ 9 (the medium laser's long range).
- Split panel (per game, Welch z): contact rounds per game; share of rounds with line of sight at
  the RL unit's turn (sim `compute_los` on the trace positions, both backends); hit points lost per
  contact round by each side; the opponent's displacement per round (hex distance between
  consecutive trace positions; the RL side's as the control: same policy); mean firing range.

## Hypothesis and prediction

The row's prediction: the sim is within 5 win points of Java (60 %). The scripted policy does not
dance, so both backends should give few met-and-stalled draws; if there is a gap, the sim's
Princess Locust is harder to pin down (more draws, more opponent displacement per round, less
damage per contact round to her) — 25 %; 15 % a gap the other way or carried by something else.

## Decision rule (fixed before any game is played)

Pooled over the four start pairs, sim against Java:

- **(A) Agrees** — the cell is a usable reference as far as Princess's play goes: WIN, LOSS, DRAW and
  met-and-stalled-draw shares each within 5 points, and none flagged under the parity rule
  (≥ 3 points and |z| ≥ 2.58).
- **(B) Gap** — any of the four shares differs by ≥ 5 points with |z| ≥ 2.58: a sim-fidelity gap.
  Split it with the panel above (which side's quantities differ at |z| ≥ 3), log a proposed
  BACKLOG row with the Java file:line the split points at and its size in games.
- **(C) Small residual** — flagged (3–5 points, |z| ≥ 2.58) but no 5-point gap: reported, the cell
  carries a caveat, the split is shown but no row is required.

What each branch changes: (A) the 25.3 % is a policy / recipe property of the cell (time cost,
the dance), not a sim error, and the cell can stand in BASELINES; (B) the cell is marked as a sim
gap in BASELINES and the fix row is sized before any recipe experiment uses it; (C) between.

## Runs

## Results

## Conclusion

## Next steps
