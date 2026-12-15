# Princess's `MoveToContact` switch and long-range paths: port, per-decision pins, Downtown re-read

> **Bottom line** — *Princess's MoveToContact switch and long-range paths* · kind `sim-port` · verdict `ported`
> **Q:** Can the sim's Princess rank Java's long-range list decision by decision, and does that close the Downtown stall cells?
> **A:** Exact per decision on boards without buildings; Trebuchet and Locust Downtown gaps closed (draw gap +19.2 to +0.1), Preta overshot past Java, pocket stalls gone. Leveling target and buildings not ported.

Date: 2026-11-28 → 11-29 · Status: concluded 2026-11-29, review fixes applied the same day — **ported; exact per decision on the boards without buildings (501 of 501), ranks and pick bit-exact where the lists agree; Trebuchet Downtown closed (DRAW +19.2 → +0.1), Locust Downtown closed after the collapse-rule fix (WIN −8.3 → +0.3, LOSS +8.2 → +1.1), Preta Downtown moved past Java (DRAW +13.3 → −7.5; LOSS +5.1, z +1.7 — see the Downtown split before reading it as a regression), pocket stalls gone**
Git: megamek-gym branch `princess-mtc` (first port `5993ada`, sim code final at `fb982c4` after the review fixes; on `batch-integration` `55be2c4`: master + skid rule, deep-water jump, water cover, unmoved-enemy estimate); megamek `ce1c938d5f` for the game (main checkout, untouched) and branch `rl-mtc-dump` `4496dba65f` (own worktree, logging only) for the Java collections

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
2. **Decorations at buildings and the bridge.** Java's decoration search (as her unit-path search)
   steps into buildings the sim's does not and cannot turn on a roof above level 2 (`MoveStep
   .isMovementPossible` reads a building hex as its ground level for a unit that began the move on the
   ground, MoveStep.java:3172-3178): Downtown, 10 lists, verified on one decision, unverified for the
   others. BattleForce 2 Jenner, 11 lists: the bridge hex (2,6), paths legal in the sim and illegal
   in Java (verified by the end hexes). BattleForce 2 Preta, 2 lists (seed 2 rounds 7 and 16): depth-1
   water hexes, paths illegal on both sides — neither bridge nor building, cause unverified
   *(corrected 2026-11-29: the first version put all 23 down to buildings / the bridge)*.
3. **Her own unit inside a building** (it fell or skidded in), **Java's second movement turn**
   after a failed get-up, **the enumerator thread** (lists from an earlier state): not in the sim;
   decisions left out with counts. (The RL unit inside a building is no reason to leave a decision
   out: see the pins.)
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

*(Table and text as of the review fixes, 2026-11-29; the first version's numbers in the section
"Review fixes" below.)* Left out, by reason (pinned): her second movement turn of a round 18;
enumerator thread 11; her own unit not at the elevation it has in the sim (inside a Downtown building)
10. Compared: 1,160 — among them 170 with the *RL unit* off the sim's elevation (inside a Downtown
building 159, depth-1 water with elevation 0 6, an open hex below its level 5), 8 with a jump-jet hit
(the sim's unit given Java's jump MP) and the one unit without walk MP (no search on either side).

| stage | Woodland + Desert Mountain 2 | BattleForce 2 | City (Downtown) |
|---|---|---|---|
| search: destination order, closest, ground path, jump path (steps, MP, costs, elevation) | 403 of 403, + 109 crippled-enemy (no path) | 124 of 124, + 44 | 441 of 441, + 38 |
| list: order, clipped path, similar unit paths | 40 of 40 | 33 of 33 | 160 of 160 |
| list: decorations (multiset) | 40 of 40 | 20 of 33 | 150 of 160 |
| decision, her unit paths Java's: behaviour + ranked set, both ways | **501 of 501** | 75 of 80 | 179 of 207 |
| decision, unit paths not Java's (existing gaps; not compared) | 11 | 88 | 273 |
| long-range list ranked, unit paths and behaviour Java's: rank and expected damage of Java's first 20 paths bit for bit, her pick first under the sim's keys (anchor: Java's logged one) | 135 of 146 over the boards (2,574 paths); 10 with a stored path the sim's list lacks, 1 with stored units that postdate the decision | | |

The first version's one open-board miss (Desert Mountain 2, Locust, seed 2, round 17: an unvalidated
list with three paths that have expected damage against the unmoved RL unit in Java and none in the
sim) was a **port error**, not the unmoved-enemy estimate: Java clips only the copy of a path it
stores and still reads the path as listed for the unmoved-enemy estimate, the aggression distance and
the enemies' median (BasicPathRanker.java:833, :851, :891, :974, :1001); the sim scored everything at
the clipped end. Fixed (`af74aad`); the decision is exact. The trigger on Java's own record of every ranking pass:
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

### Parity gate on the first port (added 2026-11-29; not part of the pre-registered rule; the final code's is in "Review fixes")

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
- **No cell worse by the rule** (no WIN / LOSS / DRAW share moved ≥ 5 points away from Java with
  paired |z| ≥ 2.58 in the re-read). Not the whole picture: the Preta's LOSS gap went from −7.2 to
  +5.1 (through zero, 12.3 points) and the gate flags LOSS for the Preta and, on the first port, the
  Locust. The section "Downtown split" below decomposes it: about a third of Java's Preta games (and a
  fifth of its Locust games) have the scripted RL unit lying in a building for five rounds or more,
  which the sim does not have, and those games are mostly draws. *(Corrected 2026-11-29: the first
  version said "no cell worse" without the split.)* Locust Downtown improves without being targeted
  (WIN −8.3 → −1.3 on the first port, +0.3 after the collapse-rule fix). Hunchback prediction
  ("changes most") wrong: it barely moves. Parking cells unchanged, as predicted: their gaps
  (BattleForce 2 +6.8 WIN, Woodland −6.9) are not this.

**What it changes:** the sim's Princess no longer parks where Java's walks on, and a unit with a gyro
or hip hit ranks her long-range list as Java's does. The batch retrain's Downtown columns for the
Trebuchet, Preta and Locust would have been trained against a parked opponent without it.

## Review fixes (2026-11-29)

An independent review of the first port (`d731c10`) returned "merge after fixes". Each finding was
reproduced before the change; the fixes are one commit each on the branch.

| finding | what was wrong | fix | pins before → after |
|---|---|---|---|
| F1, port error | In a list ranked unvalidated Java clips only the copy of a path it stores (`BasicPathRanker.rankPath`: `pathCopy` :833, clipped by `calculateMovePathPSRDamage` :851) and reads the path as listed in `evaluateUnmovedEnemy` (:891, flank kick included), `distanceToClosestEnemy` (:974) and the enemies' median (:1001; the enemy's hex in 1 v 1). The sim scored everything at the clipped end. | `princess.score_move_parts` reads `"clipped_from"` for those terms (`af74aad`) | open boards 496 of 497 → 501 of 501 (with F2's decisions); `KNOWN` pin removed |
| F4, collapse rule | `PathRanker.willBuildingCollapse` (PathRanker.java:531-573) checks every step's hex with her weight + 10 plus every unit in the building (`BotClient.getMassOfAllInBuilding`, BotClient.java:753-770): a turn, `GET_UP` or `CLIMB_MODE_ON` on her start hex counts her own weight twice. The sim checked entered hexes without any unit's mass (and the start hex for `climb_start` paths only). | `princess_paths.will_building_collapse` for her unit list and long-range list (`725021a`); the RL list's filter is another branch's | Downtown Locust `behavior` 1 + `set` 3 → ok 4 (seed 0 rounds 7-9: she stands on a CF 40 roof, Java ranks 1 path, the sim ranked 271); UrbanMech `set` 2 → ok (seed 1 rounds 8, 11) |
| F2, filters too wide | 180 "elevation" decisions were left out although her own state was the sim's in 170; 8 "mp" decisions only lacked a jet hit; 1 of the 12 "enumerator thread" decisions has no search by rule (no walk MP). | compared (`e4f0b77`) | compared 981 → 1,160; with the RL unit off the sim's elevation: search 170 / 170, list 79 / 79, behaviour 168 / 170 (two pinned: RL unit prone in depth-1 water, Java sees no damage; unverified), ranked sets differ in 17 (unverified) |
| F3, rank and pick pinned nowhere | the fixture had no herding anchor | fixture rebuilt from the same raw collections with Java's logged anchor and her logged armor total (no games); new test (`0d506e8`) | 146 decisions rank the long-range list with Java's unit paths and behaviour: rank and expected damage of Java's first 20 paths bit for bit in 135 (2,574 paths), her pick first under the sim's keys in all 135; 10 hold a path the sim's list lacks; Downtown Trebuchet seed 2 round 5 is the leveling target scored by `calcDamageToStrategicTargets` (verified on the record: target (10,16), every path with damage ends next to it); Woodland Trebuchet seed 4 round 3 is a stored observation that postdates her failed get-up (logged armor 84, stored 79; verified) |
| F7, decoration cause | text said buildings / bridge for all 23 lists | docstring, tracker and this entry corrected; per-list terrain pinned (`e012d37`) | BattleForce 2 Jenner 11 (bridge hex, verified), Preta 2 (depth-1 water, unverified), Downtown 10 (buildings) |
| F8, stale docs | `princess_paths.py`, `sim/CLAUDE.md`, `CLAUDE.md` (reply blocks), `game_hash.py` hooks | corrected (`e012d37`) | — |
| F9 | `_decoration_search` is a third copy of the Java-order search | test: equal to `movement._facing_bfs_deque(java_search=True)` from an empty seed on 285 searches (`74f8c01`) | — |

Corrections to statements of the first version (kept above where marked): the open-board miss was a
port error, not the unmoved-enemy estimate; the 180 / 8 skipped decisions were comparable (170 + 8);
"no cell worse" needed the split below; the decoration differences are not all at buildings.

### Whole-game re-read on the final code (`fb982c4`; same seeds, same Java records, same rule)

Games that differ from the first port's: Trebuchet 2 of 2,000, Preta 1, Hunchback 0, Jenner 47,
UrbanMech 89, Locust 1,165 (the collapse rule: a 20 t unit on a CF 40 roof), parking cells 1 and 2 of
1,000. Sim − Java, base → final:

| cell | WIN | LOSS | DRAW | met-and-stalled | pocket stall |
|---|---|---|---|---|---|
| Downtown Trebuchet | −4.4 → +3.6 | −14.8 → −3.7 | **+19.2 → +0.1** | +15.4 → +1.0 | +21.2 → +1.7 |
| Downtown Preta | −6.1 → +2.4 | −7.2 → +5.1 (z +1.7) | **+13.3 → −7.5** (z −3.0) | +15.7 → −1.2 | +18.3 → −2.4 |
| Downtown Hunchback | +0.9 → +0.6 | −4.7 → −2.3 | +3.8 → +1.7 | +2.9 → +1.0 | +0.5 → +0.1 |
| Downtown Jenner | −2.8 → −2.7 | +2.6 → +2.5 | +0.2 → +0.2 | −0.5 → −0.7 | +0.1 → 0.0 |
| Downtown UrbanMech | −3.1 → −2.7 | +5.0 → +3.2 | −1.9 → −0.5 | −0.4 → +0.6 | +0.2 → +0.3 |
| Downtown Locust | **−8.3 → +0.3** (z +0.2) | **+8.2 → +1.1** (z +0.5) | +0.1 → −1.4 (z −1.0) | +1.6 → +0.2 | 0 → 0 |
| parking Jenner BattleForce 2 (3,13) | +6.5 → +6.8 | −7.9 → −7.8 | +1.4 → +1.0 | +0.1 → 0.0 | — |
| parking Jenner Woodland (6,5) | −7.1 → −6.9 | +7.1 → +6.5 | 0.0 → +0.4 | −0.3 → 0.0 | — |

Against the rule nothing changes for the target cells (Trebuchet closed, Preta moved); the Locust's
LOSS gap of the first port (+4.3, z +2.1) is gone with the collapse rule. Records: session scratchpad
`fix/reread/final/`, table `fix/table_final.md`.

### Downtown split (a decomposition, not a causal estimate)

The stored records keep no elevation; the class is a proxy: games in which the scripted RL unit lies
prone on one building hex for ≥ 5 consecutive rounds (in Java: it fell or skidded into the building;
the sim has no unit inside a building). Java records: the skid re-read's and the Locust reading's;
sim: base `55be2c4` and the final code, 2,000 games a cell.

| unit | arm | games in the class | their W / L / D | the other games: W / L / D % | the class's share of all games as W / L / D points |
|---|---|---|---|---|---|
| Preta | Java (300) | 95 (31.7 %) | 9 / 31 / 55 | 11.2 / 75.6 / 13.2 | 3.0 / 10.3 / 18.3 |
| Preta | sim base | 1 (0.1 %) | 0 / 1 / 0 | 4.6 / 54.8 / 40.6 | 0 / 0.1 / 0 |
| Preta | sim final | 1 (0.1 %) | 0 / 1 / 0 | 13.1 / 67.1 / 19.9 | 0 / 0.1 / 0 |
| Locust | Java (600) | 135 (22.5 %) | 12 / 74 / 49 | 20.9 / 74.8 / 4.3 | 2.0 / 12.3 / 8.2 |
| Locust | sim base | 51 (2.5 %) | 0 / 43 / 8 | 10.2 / 78.4 / 11.4 | 0 / 2.1 / 0.4 |
| Locust | sim final | 37 (1.9 %) | 1 / 32 / 4 | 18.8 / 71.1 / 10.1 | 0.1 / 1.6 / 0.2 |
| Trebuchet | Java (300) | 40 (13.3 %) | 2 / 26 / 12 | 25.0 / 65.0 / 10.0 | 0.7 / 8.7 / 4.0 |
| Trebuchet | sim base | 0 | — | 17.9 / 50.2 / 31.9 | — |
| Trebuchet | sim final | 0 | — | 25.9 / 61.3 / 12.8 | — |

Reading: 31.7 % of Java's Preta games are in the class and 58 % of those are draws (18.3 points of
Java's 27.3 % draws); outside the class Java's Preta loses 75.6 % and the sim's 67.1 %, so the sim's
LOSS excess over all games (+5.1) is not the sim's Princess beating the scripted side more often
game for game — it is the missing class, whose games rarely end. The same shape for the Locust (class
22.5 % in Java, 1.9 % in the sim). The split conditions on something that happens during the game
(and the proxy is not the rule), so it sizes the missing class; it does not say what the outcome
shares would be with units inside buildings ported.

### Parity gate on a scratch merge of the final code

`outcome_parity.py gate` of branch `parity-gate` (`28f975f`) merged into `fb982c4` in a scratch
worktree (`d062302535`, not committed to the branch): 61 cells, 25,000 sim games, 544 s at 6 workers,
compiled pathfinder. **No group MOVED**; the same four BRANCH groups as on the first port, all Downtown
`princess` cells; the 7 KNOWN groups and every other verdict unchanged.

| group | branch | sim − Java on the gate's seeds (accepted → final) |
|---|---|---|
| Trebuchet Downtown | B → A | DRAW +16.8 → −1.2, CAP +16.8 → −1.8, LOSS −13.0 → −3.2, WIN −3.8 → +4.3; nothing flagged |
| Hunchback Downtown | B → A | DRAW no longer flagged (+2.0, z +0.9) |
| Locust Downtown | B → **A** (first port: B → B) | WIN −9.8 → −1.1, DRAW +6.1 → −2.3, CAP +7.2 → −1.4; LOSS +3.4, no longer flagged (first port +5.9, z +3.7: the collapse rule) |
| Preta Downtown | B → B | DRAW +13.0 → −10.7, CAP +13.3 → −10.0, WIN −6.5 → +1.8; **LOSS −6.5 → +8.8 flagged (z +2.7)** |

The Preta's flags are the cell the Downtown split is about: its cause for the gate's table is the
missing class (RL unit inside a building: 31.7 % of Java's games, 58 % of them draws), proposed as
BACKLOG row 1 below; not a measured cause.

### Speed (output-identical, `fb982c4`)

Per-decision memos in `princess._order_keys` (armor bias, range damage sums, range to the enemy's
area, line-of-fire test, one score per distinct end state), her unit's MP / piloting values and the
skid memo read once per long-range list, the list built once per `ranked_list` call, a heap beside
the A*'s map, no collapse test on a board without buildings. Gate: scratch game-hash reference recorded
on the parent commit with this branch's hooks (296 + 64 games; compiled = pure Python), IDENTICAL
after in both pathfinder forms; every list and key of the 1,160 compared fixture decisions equal.
Single process, compiled pathfinder, a machine shared with another agent's runs (two alternating
repeats; read as about −10 to −20 %):

| loop | Trebuchet Downtown, before → after | Locust Downtown, before → after |
|---|---|---|
| `outcome_parity` game loop, 60 games (870 / 1,088 rounds, the same games), ms per round | 4.1, 4.4 → 3.6, 3.9 | 7.8, 8.9 → 6.5, 6.4 |
| `game_hash.py time`, 40 games (random policy), ms per step | 5.8 (8.9 under load) → 5.2, 5.5 | 9.9 (15.4 under load) → 9.1, 9.1 |

## Next steps (proposed BACKLOG rows)

1. **Preta Downtown DRAW −7.5 after the port**: the Downtown split puts 18 points of Java's draws in
   games with the RL unit inside a building (the sim: none), so the first thing to port is **units
   inside buildings** (a fall or skid into a building hex, the basement); then split the rest by
   pocket visits and `MoveToContact` exits; the leveling-target branch (5 of 339 lists) and P(stay)
   0.38 vs 0.52 after that.
2. **Decoration / unit-path search at buildings**: port `MoveStep.isMovementPossible`'s building rule
   (a building hex counts as its ground level for a unit that began the move on the ground; no turn on
   a roof above level 2) into the Java-order search. It is the cause of most "unit paths differ" on
   Downtown (169 of 309 compared decisions) and of the decoration differences; changes the RL list too.
3. **Leveling target**: Princess fires at the building in her way and returns to her unit paths when
   it is in sight. Needs fire at building hexes and Java's LOS to a building target.
4. *(Resolved by the review fixes, 2026-11-29: Desert Locust seed 2 round 17 was the clipped-path
   scoring, Downtown Locust seed 0 rounds 7-9 the collapse rule's mass term.)*
5. **Passive opponent start hexes** must be re-measured on this sim (she moves inside the pocket
   now; `test_data_file_reproduces_the_tool` is already deferred to the batch).
6. **More jumper collections** (review F5): the jump long-range path and its decorations are pinned on
   the Jenner and UrbanMech cells of this fixture only; the jump decoration's step order is not Java's.
7. **`_Search.child` deviations** (review F6): three small ones no board of the sim exercises
   (tracker note); port or pin them when a board does.
8. **`isMovementPossible` at buildings**, **1 v N** (team-mates' leveling targets, friendly units in
   buildings): as items 2 and 6 of "Where the port stops".
9. **Ranked sets with the RL unit inside a building** (17 fixture decisions, Preta 14 / Trebuchet 3) and
   the two behaviour differences with the RL unit prone in depth-1 water: causes unverified.
