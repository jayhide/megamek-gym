# Princess's unmoved-enemy damage estimate: port, per-path pins, parking-cell re-read

Date: 2026-11-28 · Status: concluded 2026-11-28 — **ported exactly; Woodland parking cell moved +15.6 toward Java (gap −21.8 → −6.2), BattleForce 2 unchanged in wins (+15.2) although Princess's range there is now Java's**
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

All measured here, 2026-11-28, workstation (3 threads).

### Per-decision pins (`tests/test_princess_unmoved.py`)

| fixture (unmoved-enemy decisions) | before (master `39454bf`) | port |
|---|---|---|
| herding fixture (Woodland six mirrors + Desert Mountain 2), every stored ranked path | rank exact on 84 of 811 | expected damage exact on all 805; rank exact on 662, off by the facing term only on 143 |
| same, Java's pick first under the sim's order where every stored rank is exact | 23 checkable | 566 of 566 checkable |
| path fixture (four boards), every stored path's expected damage | — | exact on 354; Downtown's 22 with the RL unit in depth-2 water exact once its jump MP is removed there (deep-water jump rule, not ported) |
| physical fixture, RL unit's potential end positions vs Java's set | 142 of 150 (legal list) | 145 of 150 (the five: Java's cached set) |

The facing term (`FacingDiffCalculator`) is a separate gap: the sim rounds the
bearing half to even (a hex due west: 4; Java's `Coords.direction`
`Math.round`: 5) and adds rear armor to the side bias (Java: front only); a
test-side port of Java's rule makes 137 of the 143 exact, the other six sit on
a 30° boundary (float rounding of Java's `Math.tan` / `Math.atan`).

Two neighbouring pieces were needed for exactness and are in the port: the
AMS counts in `getMaxDamageAtRange` (damage 2 within one hex; the herding
fixture's moved-enemy Preta decisions go rank-exact 35 → 118 with it), and
the RL unit's potential end positions come from Princess's enumerator
(`candidate_paths`), not the RL legal list (also the flank-kick input).

### Parking cells, sim-only re-read (1,000 games, same seeds as the `e79768e` records; Java 200 stored)

| cell | sim before | sim port | paired change (z) | Java | gap before → port (z) | fire range before / port / Java | Princess range at H before / port / Java | report flags before → port |
|---|---|---|---|---|---|---|---|---|
| BattleForce 2 (3,13) | 76.4 | 76.2 | −0.2 (−0.1) | 61.0 | +15.4 → **+15.2 (+4.1)** | 2.62 / 3.02 / 3.12 | 2.45 / 3.21 / 3.01 | 8 → 7 |
| Woodland (6,5) | 53.7 | 69.3 | **+15.6 (+8.1)** | 75.5 | −21.8 → **−6.2 (−1.8)** | 1.57 / 2.29 / 2.69 | 1.04 / 1.71 / 1.87 | 17 → 1 |

Decision rule: Woodland **moved** (≥ 3 toward Java, z +8.1, gap 6.2 > 5 by
1.2 points; within 2 SE of Java); BattleForce 2 **no** (wins unchanged), though
the distance signature the stationary-Jenner entry named closed there
(Princess's range at the parked hex 3.21 vs Java 3.01). BattleForce 2's
remaining flags are the RL Jenner's deaths: Java kills it by engine hits in
13.5 % of games, the sim in 1.9 % (z −7.8); RL hit points lost per round at
the parked hex 3.59 vs Java 5.01 — damage dealt to a unit in depth-1 water,
not where Princess stands.

Speed (`tools/validation/game_hash.py time`, 4 games × 35 cells, pure-Python
pathfinder, 3 jobs; the games differ between trees): 13.9 → 14.5 ms per step
step-weighted, within the spread of different trajectories; the RL unit's
paths are now enumerated with Princess's enumerator instead of the legal-move
enumerator (one search either way).

## Conclusion

Prediction partly wrong: the port **moved** the Woodland cell by 15.6 points
(predicted < 5) and left BattleForce 2's win share where it was, while
making Princess's distance to the parked unit Java's on both boards. The
estimate was the carrier of the Woodland gap (she no longer sits adjacent on
the hill); on BattleForce 2 the remaining +15 is not Princess's position.

## Next steps

- BattleForce 2 parking cell: why Java's Princess kills a Jenner parked in
  depth-1 water by engine hits 7× as often (critical hits through partial
  cover / hit table in water, or Princess's fire plan against it). Split the
  stored Java records' damage by location against the sim's.
- Facing term: port `Coords.direction` (IdealHex atan, `Math.round`) and
  front-only armor bias into `princess._facing_diff`; pinned by this
  fixture's 143 facing-only decisions.
- `MoveToContact` (the trigger now fires as in Java: every path at zero
  damage when the RL unit is close and unmoved).
