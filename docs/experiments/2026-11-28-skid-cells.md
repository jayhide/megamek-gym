# Which scoreboard cells does the missing skid rule touch?

Date: 2026-11-28 · Status: running
Git: entry on master; measured on sim `8d67aeb` (clean worktree; `megamek_gym/` identical to `a210803`, the Locust Downtown reading's sim); megamek `ce1c938d5f` (main checkout, compiled classes newer than every source file, not edited)

## Question

BACKLOG "Which BASELINES cells the skid gap touches" (proposed in `8d67aeb`). The
[Locust Downtown parity reading](2026-11-28-locust-downtown-parity.md) found Java's pavement skid
(`Entity.checkSkid`, unported) pushing a unit off the board in 30.5 % of Locust Downtown games against
Princess and the sim 14 LOSS points away. For the mirror cells on the two boards with paved roads —
City (Downtown) for the Trebuchet, Hunchback, Preta, Jenner and UrbanMech, BattleForce 2 for all six —
how far apart are sim and Java whole-game outcomes under the same scripted policy, and in what share of
Java games does a skid decide or shape the game?

## Instrument and cells

`tools/validation/outcome_parity.py` (unchanged), 40-round cap, forced withdrawal off on both, the
scripted RL side holding 1 / 4 / 7 hexes per game at ε 0.2.

- **`princess` arm** (decision): RL side scripted, opponent Princess (sim port / Java).
- **`dual` arm** (diagnostic only, not in the rule): both sides scripted — the rules engine without
  Princess.

Start pairs, two per board, the same for every unit of a board (all inside every unit's training zones,
passive opponent starts excluded, checked against `MegaMekSimEnv` zones at `8d67aeb`):

- Downtown: (8,1) / (8,16) and (13,0) / (5,15) — the Locust reading's first two pairs, so its stored
  records on these pairs are a like-for-like 12th row (*carried over*, re-read here).
- BattleForce 2: (8,1) / (8,16) (the tool default) and (0,0) / (7,16) (first draw of
  `random.Random(20261129)` from the common zones).

Counts per cell: `princess` Java 150 games per pair (300 a cell, seeds 0–149), sim 1,000 per pair
(2,000, seeds 0–999); `dual` Java 75 per pair (150, seeds 0–74), sim 1,000 per pair. Java 8 lanes,
reused JVMs, ports 18000+. Sim 8 workers, compiled pathfinder built from the worktree's sources.

Power: Java 300 / sim 2,000, SE of a gap 2.4 (share near 20 %) to 3.1 points (near 50 %). A gap must
be about 6.5–8 points to reach |z| 2.58; **a cell reading (A) here means "no gap of about 7 points or
more", not "within 5"**. This is the first reading; a cell that lands near the line can be topped up
from the stored records.

## Definitions (fixed before any game is read)

As in the Locust reading: **met** = firing-phase distance ≤ 3 in some round; **met-and-stalled draw** =
`DRAW:round_cap` and met. From the Java records (the sim has no skid roll):

- **pushed off** (per side): the unit's end is `destroyed_other` (Java `removal_condition` ≠ 0, which
  `end_label` misreads as `ammo`) in a game with at least one "running & turning on pavement" piloting
  roll; reported with the share whose last recorded hex is on the board edge, as a check.
- **skid share** of a cell: games with either unit pushed off, % of games.
- **pavement rolls per game** and share of games with at least one; falls per game and prone share of
  rounds per side, sim vs Java.

## Hypothesis and prediction

The row's prediction: the faster units, which run more, are flagged on both boards; the slow units'
Downtown cells within 5 points. Mine, per cell (branch of the rule below / Java skid share):

- Downtown: Jenner (B) / 15–30 %; Trebuchet and Preta (C or B) / 5–15 %; Hunchback (A) / under 5 %;
  UrbanMech (A) / about 0 (3 MP run: a short skid).
- BattleForce 2 (17 paved hexes, not on the direct line between the default starts): every cell (A)
  with a skid share under 5 %, except the Locust and Jenner, (A or C) with 2–8 %.

## Decision rule (fixed before any game is played)

Per cell, `princess` arm, pooled over its two pairs, sim against Java, the Locust reading's rule:

- **(A) Agrees**: WIN, LOSS, DRAW and met-and-stalled shares each within 5 points, none flagged
  (≥ 3 points and |z| ≥ 2.58).
- **(B) Gap**: any of the four differs by ≥ 5 points with |z| ≥ 2.58.
- **(C) Small residual**: flagged (3–5 points, |z| ≥ 2.58), no (B).

BASELINES flag per cell:

- **"sim gap: no skid rule"** — (B) and a Java skid share ≥ 5 %.
- **"sim gap"** (cause not the push-off) — (B) with a skid share under 5 %: a proposed BACKLOG row
  with the panel's lead.
- **"skid caveat"** — (C), or (A) with a skid share ≥ 5 % (Java ends the games differently even if
  the shares happen to agree).
- **no flag** — (A) and a skid share under 5 %.

Urgency of the port per unit: the number of (B) cells and the skid share. The `dual` arm and the
panel (falls, prone rounds, pavement rolls) are reported for the split, not decided on.

## Runs

## Results

## Conclusion

## Next steps
