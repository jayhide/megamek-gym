# Princess's unmoved-enemy damage estimate: port, per-path pins, parking-cell re-read

Date: 2026-11-28 · Status: in-progress
Git: megamek-gym branch `princess-unmoved` (port `fd9b680`, from master `39454bf`), megamek `ce1c938d5f` (main checkout, not rebuilt; no bridge change)

## Question

When Princess moves before the RL unit, Java scores her paths with
`BasicPathRanker.evaluateUnmovedEnemy` (BasicPathRanker.java:233-290): the
convex area of the enemy's potential end hexes (`ConvexBoardArea`), the range
to its closest point, every weapon at range 0, her own fire only when the
whole area is in her arc (`isInMyLoS`). The sim used the exact reachable hexes
and a per-hex 240° cone (BACKLOG row "Port Princess's unmoved-enemy damage
estimate"). Does the port make her ranks Java's on such decisions, and does it
close the parking cells of [2026-11-28-stationary-jenner](2026-11-28-stationary-jenner.md)
(scripted parking Jenner, sim − Java +15.4 on BattleForce 2 (3,13), −21.8 on
Woodland (6,5))?

## Decision rule (written before the sim-only re-read)

Per cell, sim-only on the port (1,000 games, the seeds of the `e79768e`
records, whose sim is master's), against the stored Java records (200 games):

- **closed**: |sim − Java| ≤ 5 win points;
- **moved**: the paired change against the `e79768e` sim records (same seeds)
  is ≥ 3 points toward Java with |z| ≥ 2, the gap still > 5;
- **no**: neither — the gap is elsewhere (`MoveToContact`, the other known
  unported piece, next).

Prediction: **no or moved, not closed**. The path-score entry
([2026-11-25-princess-path-scores](2026-11-25-princess-path-scores.md)) moved
whole Woodland games < 2 points with a scratch form of the same terms;
against a parked unit she moves first in about half the rounds, and the row
itself says the estimate is what *triggers* `MoveToContact` (her long-range
paths), which stays unported.

## Port and pins

See `docs/sim-status.md` "Moved / unmoved enemy evaluation" and
`tests/test_princess_unmoved.py`.

## Results

(pending)
