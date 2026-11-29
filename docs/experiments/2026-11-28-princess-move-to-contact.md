# Princess's `MoveToContact` switch and long-range paths: port, per-decision pins, Downtown re-read

Date: 2026-11-28 → 11-29 · Status: concluded 2026-11-29 — **ported; exact per decision on the boards without buildings; Trebuchet Downtown closed (DRAW +19.2 → +0.1), Preta Downtown moved past Java (DRAW +13.3 → −7.5), pocket stalls gone in both; no cell worse**
Git: megamek-gym branch `princess-mtc` (sim code final at `5993ada`; on `batch-integration` `55be2c4`: master + skid rule, deep-water jump, water cover, unmoved-enemy estimate); megamek `ce1c938d5f` for the game (main checkout, untouched) and branch `rl-mtc-dump` `4496dba65f` (own worktree, logging only) for the Java collections

## Question

BACKLOG row "Princess's `MoveToContact` switch and long-range paths". When no path Java's Princess
ranks has expected damage and she could do damage at range 1, she ranks another list
(`PathRanker.rankPaths`, PathRanker.java:156-168): her long-range paths, clipped, with variants and
the unit paths near them (`Princess.getMovePathsAndSetNecessaryTargets(mover, true)`). The sim ranked
her validated unit paths. Since the [stall entry](2026-11-28-downtown-stall-after-skid.md) this is the
*leading candidate* for the Downtown stall draws of the Trebuchet and Preta cells (sim − Java DRAW
+29.1 / +13.4; pocket stalls +32.2 / +16.7), not an established cause: that entry's own threshold for
the reading was not met and its stand-in closed about 8 of 29 points.

Two questions: (1) can the sim's Princess be made to rank Java's list, decision by decision, exactly?
(2) does that close the two cells?

## What Java does (read from the source, pinned on Java data below)

- **Long-range paths** are found whenever her unit paths are (`PathEnumerator
  .recalculateMovesForWorker` → `updateLongRangePaths`, PathEnumerator.java:329, :381-446): at the
  start of the movement phase, and again after an enemy move only when her unit paths are found again.
  Destinations: every targetable enemy's hex and its six neighbours, none for a crippled enemy.
  `DestructionAwareDestinationPathfinder.findPathToCoords` searches one ground path and one jump path:
  an A* over hexes that runs past her MP, with a building stepped on beyond her legal move costed as
  "leveling" (she would shoot it down).
- **The list** (`getMovePathsAndSetNecessaryTargets`, Princess.java:2955-3028): per long-range path
  (cheapest first) the path clipped to its legal steps, its "decorations" (every path a
  `LongestPathFinder` finds from the clipped path's prefixes at walk, run and sprint MP,
  `PathDecorator`), and her unit paths that end within 2 hexes of the clipped path's distance to the
  destination and use within 2 MP of its MP (`getSimilarUnitPaths`). Standing still is in it only
  when the clipped path is short.
- **When** (`rankPaths` / `validatePaths`): (a) no unit path passes validation — the list is ranked
  *unvalidated*, every illegal path cut to its legal steps by the ranker (a unit with a gyro or hip
  hit has no valid unit path: its longest paths all run); (b) no ranked path has expected damage, damage
  at range 1 > 0, behaviour `Engaged` — behaviour becomes `MoveToContact` and the list is ranked,
  validated.
- **Persistence**: none in practice. The behaviour tracker is cleared when the movement phase begins
  (Princess.java:3129); the search that precedes her decision runs with `Engaged` again in 1,182 of the
  fixture's 1,183 searches (the other, and 6 of 500 follow-up rounds in the full collection: the
  path-enumerator thread ran before the clearing, and then steers to her *enemy heat map's* hot spots —
  the known ~1 % race, not reproduced).

## Port

`megamek_gym/sim/princess_longrange.py` (new), `princess_paths.py` (`RoundPaths.long_paths` /
`calc_hex`, `validate_paths(long_range=…, reached=…)`), `game_movement.py` (`Game._opponent_moves`
returns the list she ranks last; `princess_behavior` in the opponent's move record of the round log),
`reply.py` (the reply oracle runs the same function), `princess.py` (`select_move(keys=…)`, the tie
stand-in numbers repeated entries). See docs/sim-status.md "Princess AI Fidelity".

Where the port stops (each pinned by count in `tests/test_princess_longrange.py`, cause verified
unless marked):

1. **The leveling target.** When her cheapest long-range path needs leveling, Java adds the first such
   building hex to her fire-control targets and, if a clipped path ends in line of sight of it, ranks
   her unit paths instead (Princess.java:2978-3016). The sim's Princess does not shoot buildings and
   has no line-of-sight test to a building target; it ranks the long-range list. Downtown only.
2. **Decorations at buildings.** Java's decoration search (as her unit-path search) steps into
   buildings the sim's does not and cannot turn on a roof above level 2 (`MoveStep
   .isMovementPossible` reads a building hex as its ground level for a unit that began the move on the
   ground, MoveStep.java:3172-3178). Existing gap of the unit-path search; verified on one decision,
   unverified for the others. Downtown / BattleForce 2.
3. **Units inside buildings** (a unit that fell or skidded into one), **Java's second movement turn**
   after a failed get-up, **the enumerator thread** (lists from an earlier state): not in the sim;
   decisions left out with counts.
4. **Order inside Java's `HashSet`s** (`PathDecorator`): not reproducible in Java either (identity
   hashes); decides only which of two paths to the same end state seeds the success-probability cache.
5. **Jump decorations**: which of several equal candidates reaches a node first (Java's queue order)
   is not reproduced; it decides the path's steps, not its end, MP or legality. An illegal jump
   decoration in an *unvalidated* list (case (a) above) is left out rather than clipped.
6. **1 v N**: a team-mate's leveling target becomes a long-range destination of the units that search
   after it; friendly units in buildings (`friendlyFireCheck`). Not ported.

## Per-decision pins (measured here, `tests/test_princess_longrange.py`)

Java collections with the long-range dump (megamek branch `rl-mtc-dump`; raw files
`runs/princess_paths/mtc-4496dba65f/`): 2,617 decisions of 144 games — Woodland six mirrors,
Desert Mountain 2, BattleForce 2, City (Downtown) incl. 40 games on the pocket start pair
(8,1) / (8,16). Fixture: 5 games per cell, 1,199 decisions. Tables: section "Results".

## Decision rule for the whole-game re-read (written before any game was replayed)

Instrument: `tools/validation/outcome_parity.py`, `princess` arm, sim only, against the stored Java
records — the six Downtown cells of the skid re-read (`runs/outcome_parity/skid-cells-8d67aeb/downtown/`
and the Locust reading's, two start pairs, Java 300 games a cell; sim seeds 0–999 per pair, 2,000 a
cell) and the two parking-Jenner cells (`runs/outcome_parity/parking-e79768e/`, Java 200, sim 1,000).
Two sim arms on the same seeds: **base** = `batch-integration` `55be2c4` (this branch's parent) and
**port** = this branch; the change is read paired.

Per cell, sim − Java, shares in points; met-and-stalled and pocket stall as defined in the
[stall entry](2026-11-28-downtown-stall-after-skid.md) (pocket stall: a cap draw in which Princess
stays on one hex of {(9,12), (10,12), (10,13)} for ≥ 10 consecutive rounds).

For the two target cells (Trebuchet, Preta Downtown), each separately:

- **closed**: |DRAW gap| ≤ 5 and |met-and-stalled gap| ≤ 5 after the port;
- **moved**: not closed, and the DRAW gap is at least a third smaller than the base's with the paired
  change |z| ≥ 2.58;
- **no**: neither.

The reading "the stall is `MoveToContact`" is confirmed for a cell only if its pocket-stall gap falls
to at most a third of the base's. The other four Downtown cells and the two parking cells are a
regression check: a cell is **worse** if any of WIN / LOSS / DRAW moves ≥ 5 points *away* from Java
(paired |z| ≥ 2.58); reported, not fixed here.

Predictions (mine, before the run):

- Target cells: **moved, not closed.** In the pocket the sim's Princess should now leave under
  `MoveToContact` about as often as Java's (stay 0.4–0.5 instead of 0.97); but her arrival there in
  rounds 2–3 is an `Engaged` ranking the port does not touch, and Java's `MoveToContact` there is
  partly the leveling-target branch (not ported). DRAW gap: Trebuchet +29 → +8 to +15, Preta +13 →
  +3 to +8 (Preta may reach "closed").
- Hunchback Downtown: changes most among the others (it has no damage at long range: the switch fires
  from round 1); direction unknown.
- Parking cells: BattleForce 2 stays near +15 (the gap there is the RL Jenner's deaths, not her
  position); Woodland within 5 of its −6.4.

## Results

All measured here unless marked. Workstation, ≤ 6 processes.

### Per-decision pins (`tests/test_princess_longrange.py`, fixture of 1,199 decisions)

Left out, by reason (pinned): her second movement turn of a round 18; enumerator thread 12; MP not
Java's (jet hit) 8; a unit not at the elevation it has in the sim — inside a building or basement after
a fall / skid on Downtown, under the bridge on BattleForce 2 — 180 (Downtown 176). Compared: 981.

| stage | Woodland + Desert Mountain 2 | BattleForce 2 | City (Downtown) |
|---|---|---|---|
| search: destination order, closest, ground path, jump path (steps, MP, costs, elevation) | 399 of 399, + 109 crippled-enemy (no path) | 121 of 121, + 43 | 274 of 274, + 35 |
| list: order, clipped path, similar unit paths | 38 of 38 | 32 of 32 | 82 of 82 |
| list: decorations (multiset) | 38 of 38 | 19 of 32 | 72 of 82 |
| decision, her unit paths Java's: behaviour + ranked set, both ways | **496 of 497** | 72 of 76 | 123 of 140 |
| decision, unit paths not Java's (existing gaps; not compared) | 11 | 88 | 169 |

The one open-board miss (Desert Mountain 2, Locust, seed 2, round 17): Java's unvalidated list has
three paths with expected damage against the unmoved RL unit where the sim's estimate is 0 — the
unmoved-enemy estimate, cause unverified. The trigger on Java's own record of every ranking pass:
switched exactly when no damage, damage at range 1 > 0 and `Engaged` (268 switched, 931 not; 8 with
no valid unit path; 22 with no damage at range 1), and the sim's damage at range 1 is Java's on all
1,181 first decisions of a round. On the building boards the per-decision reach is limited by the
unit-path gap, not by this port: the Jenner and Locust on Downtown have Java's unit paths in 2 and 4
decisions.

In the full collection (2,617 decisions): the leveling target exists in 17 of the 339 long-range
lists of the pocket pair and puts her back on her unit paths in 5; none on the other boards.

### Princess in the pocket (sim port, 400 games a unit, (8,1) / (8,16); Java: the stall entry's 40)

| unit | `MoveToContact` share of her decisions, sim / Java | at (9,12): P(stay) `MoveToContact` sim / Java | P(stay) `Engaged` sim / Java |
|---|---|---|---|
| Trebuchet | 26 % / 26 % | 0.55 / 0.51 | 0.93 / 0.84 |
| Preta | 38 % / 39 % | 0.52 / 0.38 | 0.97 / 1.00 |

(Sim before the port: 0.97 / 0.98 whatever the list.)

### Whole-game re-read (sim `5993ada` and base `55be2c4`, same seeds; Java: stored records)

Sim 2,000 games a Downtown cell (1,000 per start pair), 1,000 a parking cell, 0 errors; compiled
pathfinder (one build: `movement.py` / `board.py` are the base's). Shares in points, sim − Java:
base → port (paired change; z of the port against Java).

| cell | WIN | LOSS | DRAW | met-and-stalled | pocket stall |
|---|---|---|---|---|---|
| Downtown Trebuchet | −4.4 → +3.6 (+8.0; z +1.3) | −14.8 → −3.7 (+11.1; −1.2) | **+19.2 → +0.1** (−19.1; +0.1) | +15.4 → +1.0 (−14.4; +0.6) | +21.2 → +1.7 |
| Downtown Preta | −6.1 → +2.4 (+8.5; +1.2) | −7.2 → +5.1 (+12.3; +1.7) | **+13.3 → −7.5** (−20.8; −3.0) | +15.7 → −1.2 (−16.9; −0.6) | +18.3 → −2.4 |
| Downtown Hunchback | +0.9 → +0.6 | −4.7 → −2.3 | +3.8 → +1.7 | +2.9 → +1.0 | +0.5 → +0.1 |
| Downtown Jenner | −2.8 → −2.5 | +2.6 → +2.4 | +0.2 → +0.2 | −0.5 → −0.8 | +0.1 → 0.0 |
| Downtown UrbanMech | −3.1 → −2.8 | +5.0 → +3.5 | −1.9 → −0.8 | −0.4 → +0.3 | +0.2 → +0.3 |
| Downtown Locust | −8.3 → −1.3 (+7.0; −0.7) | +8.2 → +4.3 (−3.9; +2.1) | +0.1 → −3.1 (−3.1; −2.3) | +1.6 → −1.5 | 0 → 0 |
| parking Jenner BattleForce 2 (3,13) | +6.5 → +6.8 | −7.9 → −7.8 | +1.4 → +1.0 | +0.1 → 0.0 | — |
| parking Jenner Woodland (6,5) | −7.1 → −6.9 | +7.1 → +6.5 | 0.0 → +0.4 | −0.3 → 0.0 | — |

(The base gaps are the merged tree's: Trebuchet DRAW +19.2 here against +29.1 in the stall entry, which
read the skid branch alone.) Full table with every z: session scratchpad `mtc/reread/table.md`; sim
records `mtc/reread/{base,port}/`.

Speed (single process, 60 Downtown games a unit, compiled pathfinder, ms per round of
`outcome_parity`'s game loop, base → port; the games differ): Locust 14.6 → 16.0, Trebuchet 5.0 → 8.2,
Hunchback 5.3 → 5.7. In a profile of 24 Trebuchet games the port's own work (the long-range search,
the decorations, the second ranking) is about a fifth of the game time; the rest of the Trebuchet's
rise is that its games are no longer cheap parked rounds. The opt-in reply oracle runs the same
function once per RL destination and is slower wherever she switches (not measured separately).

### Parity gate (added 2026-11-29; not part of the pre-registered rule)

`tools/validation/outcome_parity.py gate` of branch `parity-gate` (`28f975f`) on a scratch merge of
this branch (`65b164cae4`, not committed to `princess-mtc`): 61 cells, 25,000 sim games, 848 s at 6
workers. No group MOVED outside the four it reports as BRANCH, all Downtown `princess` cells:

| group | branch | what the gate reports (sim − Java, its seeds; accepted → now) |
|---|---|---|
| Trebuchet Downtown | B → A | DRAW +16.8 → −1.2, CAP +16.8 → −1.8, LOSS −13.0 → −3.2, WIN −3.8 → +4.3 |
| Hunchback Downtown | B → A | DRAW no longer flagged (+2.0, z +0.9) |
| Locust Downtown | B → B | WIN −9.8 → −1.8 and DRAW +6.1 → −4.1, CAP +7.2 → −3.1 (toward Java); LOSS now flagged (+5.9, z +3.7) |
| Preta Downtown | B → B | DRAW +13.0 → −10.7, CAP +13.3 → −10.0, WIN −6.5 → +1.8; **LOSS −6.5 → +8.8 (away from Java, z +2.7)** |

The gate's Preta and Locust LOSS gaps are larger than the re-read's (+5.1, +4.3, on other seeds and
2,000 games): both say the sim's Princess now beats the scripted side more often than Java's does on
Downtown, where before she parked. Cause not measured (next steps 1–2). The 7 KNOWN groups are the
accepted table's, unchanged.

## Conclusion

Against the decision rule:

- **Trebuchet Downtown: closed** (DRAW +0.1, met-and-stalled +1.0). Prediction ("moved, +8 to +15")
  wrong: it closed outright.
- **Preta Downtown: moved, not closed** — the DRAW gap went through zero to −7.5 (z −3.0): the sim's
  Preta now draws *less* than Java's; met-and-stalled is level (−1.2). Predicted +3 to +8; the sign is
  wrong. Its LOSS gap is +5.1 (z +1.7). Candidates, not measured: Java's Preta leaves the pocket less
  under `MoveToContact` (0.38 against the sim's 0.52), the leveling-target branch, units inside
  buildings (20–45 % of Java's games there).
- **The stall is `MoveToContact`**: confirmed in both cells (pocket-stall gap +21.2 → +1.7 and
  +18.3 → −2.4, under a third of the base's).
- **No cell worse.** Locust Downtown improves without being targeted (WIN −8.3 → −1.3). Hunchback
  prediction ("changes most") wrong: it barely moves. Parking cells unchanged, as predicted: their
  gaps (BattleForce 2 +6.8 WIN, Woodland −6.9) are not this.

**What it changes:** the sim's Princess no longer parks where Java's walks on, and a unit with a gyro
or hip hit ranks her long-range list as Java's does. The batch retrain's Downtown columns for the
Trebuchet, Preta and Locust would have been trained against a parked opponent without it.

## Next steps (proposed BACKLOG rows)

1. **Preta Downtown DRAW −7.5 after the port**: split the port's Preta games against Java's by
   pocket visits and `MoveToContact` exits (stored records + the 40-game Java path collection);
   cheapest first guess to test is the leveling-target branch (5 of 339 lists) and P(stay) 0.38 vs 0.52.
2. **Decoration / unit-path search at buildings**: port `MoveStep.isMovementPossible`'s building rule
   (a building hex counts as its ground level for a unit that began the move on the ground; no turn on
   a roof above level 2) into the Java-order search. It is the cause of most "unit paths differ" on
   Downtown (169 of 309 compared decisions) and of the decoration differences; changes the RL list too.
3. **Leveling target**: Princess fires at the building in her way and returns to her unit paths when
   it is in sight. Needs fire at building hexes and Java's LOS to a building target.
4. **Unmoved-enemy estimate, Desert Locust seed 2 round 17** (and the reverse on Downtown Locust seed
   0 round 7): one path set with damage in Java and none in the sim.
5. **Passive opponent start hexes** must be re-measured on this sim (she moves inside the pocket
   now; `test_data_file_reproduces_the_tool` is already deferred to the batch).
