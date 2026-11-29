# Princess's `MoveToContact` switch and long-range paths: port, per-decision pins, Downtown re-read

Date: 2026-11-28 · Status: **port written, pins in; whole-game re-read pending** (decision rule below, fixed before it)
Git: megamek-gym branch `princess-mtc` (on `batch-integration` `55be2c4`: master + skid rule, deep-water jump, water cover, unmoved-enemy estimate); megamek `ce1c938d5f` for the game (main checkout, untouched) and branch `rl-mtc-dump` `4496dba65f` (own worktree, logging only) for the Java collections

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
  (Princess.java:3129); the search that precedes her decision runs with `Engaged` again in 1,178 of
  1,180 fixture searches (the two others: the path-enumerator thread ran before the clearing — the
  known ~1 % race, not reproduced).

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
