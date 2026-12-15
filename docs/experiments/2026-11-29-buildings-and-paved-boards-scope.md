# Units and buildings, and the paved-board residue: scope of the port (design, no code)

> **Bottom line** — *Units and buildings, and the paved-board residue: scope* · kind `scope` · verdict `decided`
> **Q:** What must be ported for units inside buildings and the paved-board residue before the Downtown and BattleForce 2 cells can be retrained, and in what order?
> **A:** A mek never walks from the street inside a building; units get inside by skids. Staged plan: paved batch (hull breach, deck, skid into a unit) in about 17 to 33 agent-hours, buildings steps in about 64 to 90.

Date: 2026-11-29 · Status: **scoping document** — no sim change, no JVM run, no test run. Read on master
`5e153e9` (sim `7830c0d`), megamek `ce1c938d5f`. Evidence: the Java source, the stored Java state corpus
(`runs/java_corpus/ce1c938d5f/`: 1,030 slim games and the raw records of the 26 `skid` Downtown games, which
keep per-step elevations and the board's terrain strings), a full-corpus comparison of today's sim against it
(a results file another agent recorded on master today, read with `java_corpus.py report`), and the accepted
parity table. Scratch scripts and their outputs: session scratchpad `bldg2/` (not kept).

Why: the scoreboard cells on City (Downtown) and BattleForce 2 (six units each) are held from the retrain
(user decision 2026-11-29, [open-board retrain](2026-11-29-open-board-retrain.md)) until units inside
buildings and the paved-board residue are dealt with. This document says what that is, how often each part
occurs, how to stage it, and when each board can go to the box.

Corpus caveat that applies to every frequency below: the Downtown games are scripted (132 engage-script
games with 50 % random legal moves, half of those preferring a move that rolls piloting; 25 random-move skid
games), not games of a trained policy. Skids are over-represented compared with a policy that has learned
the fall-risk channel. The frequencies rank the sub-rules; they are not what a trained cell will see.

## 1. When a unit is inside, on the roof, or cannot enter

### The settled answer

**A mek never walks or runs from the street into the inside of a building in this harness.** Climb mode is
on (default `true`, GUIPreferences.java:583; `Entity.climbMode` is initialised from it, Entity.java:848, and
reset to it each round, :7383; the RL bridge and Princess add no climb-mode step for buildings). With it:

| Step (ground movement) | Java rule | Elevation of the step | Legal? | Corpus (Java's own paths, 26 raw Downtown games, 386 move states) |
|---|---|---|---|---|
| street → building of height ≤ 2 | `Entity.calcElevation` branch A (Entity.java:2421-2423): `assumedElevation == buildingCurrent` (0 == 0 on open ground), climb, mek → next hex's roof | roof | yes, subject to the collapse filter | 9,903 steps, every one at roof elevation; 845 on legal paths |
| street → building of height ≥ 3 | same branch puts the step on the roof; the climb check rejects a rise above `getMaxElevationChange()` = 2 (MoveStep.java:2544-2565) | roof (never used) | **never** | 2,730 steps, every one on a path Java marks illegal; 0 legal |
| roof → adjacent roof | branch A | roof | yes if the rise is ≤ 2 (same check) | 4,470 steps, all roof; legal up (111) and down (121) |
| inside (elevation 0) → taller hex of height ≥ 3 | branch B (Entity.java:2427-2434): `buildingNext + level > maxElevationChange` and climb → `next.getLevel()` | **inside** (ground floor) | yes | 91 steps, all inside; 2 on legal paths |
| inside → hex of the same or lower height, the unit's hex has **no basement** (rolled NONE) | branch C (Entity.java:2445-2448): the entity's own `elevation == -current.depth(true)` → `buildingNext + level` | **roof** (a rise of the whole building in one step; MP 1 + height) | yes (the altitude test reads the floor, below) | 84 steps (44 from a hex rolled NONE, 40 from a mid-path hex not yet rolled), all roof; 6 legal |
| inside → same or lower, the unit's hex has a basement of depth 1–2 (not collapsed) | no branch fires (0 ≠ −depth) | **inside** | yes | 325 steps, all inside; 128 legal |
| inside or basement → street | branch C or none | ground | yes | 5,437 steps; 833 legal |

The elevation of a step inside therefore depends on the **basement type of the hex the unit started in**, which
is dice: `Building.rollBasement` (Building.java:315-346) rolls 2d6 the first time a unit enters the hex
below the roof (2 two-deep feet, 3 one-deep feet, 4 / 10 one-deep, 11 one-deep head, 12 two-deep head, else
none: 24 in 36 none). Downtown's board file has no basement tag on any of its 133 building hexes; the raw
records show 9 rolled hexes (6 none, 2 one-deep head, 1 two-deep head).

`MoveStep.isMovementPossible` :3170-3179 ("when entering from ground level in climbMode, use floor
elevation") does **not** put the unit on the floor. It sets only the altitude that the up / down limit and
the backward-step test read, for a unit whose own elevation at the start of the move is 0. Its effects in the
records: a backward step from the street onto a roof is legal in Java (44 such steps on legal paths; the sim
forbids a backward step across any elevation change, movement.py:1702), and the whole-building rise of branch
C passes.

Jumps land on the roof (`MoveStep` :532-591; 4,730 legal jump steps onto building hexes in the records, 2,910 of
them from the street, all at roof elevation, heights up to 9 with jump MP allowing). A jump out from inside is legal (126 legal steps); a
jump from inside to another hex of the same building is not (MoveStep.java:3634-3651); the "below-roof" rule
(:3620-3632) exempts the first step.

### How units get inside (157 played Downtown games, 3,989 observations, 7,632 unit-observations)

| Arrival inside a building or basement | n | |
|---|---|---|
| skid (failed "running & turning on pavement" roll), ending on the ground floor | 47 | prone on arrival; 45 from the street, 1 off a roof, 1 from another building hex |
| skid, ending in a basement (basement collapse under the unit, `BuildingCollapseHandler.checkForCollapse` :221-247) | 6 | elevation −1 or −2, prone |
| displaced into the building by another unit's skid (accidental charge) | 1 | "moving through Hardened Building" roll, failed |
| fall after a failed "moving backwards over an elevation change" roll | 1 | |
| walked / ran in from the street by a chosen path | **0** | |
| moved from one inside hex to another by a chosen path | 1 | plus 1 unit dropping into the basement of the hex it lay in |
| "standing inside" a light building two observations after a unit lay there | 2 | **not inside**: the path there rolls "entering Rubble" — the hex had collapsed; the slim corpus keeps no board state (see section 7) |

So 55 arrivals inside, 53 of them skids. The 53 from the street by building: height ≤ 2: 13, height ≥ 3: 40 (the
tall buildings a unit cannot walk into are where most skids end); light 15, medium 19, heavy 8, hardened 11. By
unit: Locust 16, Preta 14, Jenner 13, Trebuchet 5, Hunchback 4, UrbanMech 1.

Arrivals on a roof: 43 (17 from the street, 21 roof to roof, 5 after getting up), all by a chosen move, on
medium (CF 40) and heavy buildings only: the RL list's collapse filter (weight + 10 + mass in the hex > CF,
RLBotClient.java:1705-1737) rules out every light building for every unit and CF 40 for all but the Locust
and the UrbanMech; heavier units reach roofs only by jumping (Jenner).

### What that implies (frequencies)

| Quantity | Value |
|---|---|
| played Downtown games with a unit inside / in a basement at some point | 45 of 157 (28.7 %) |
| ... with a unit on a roof | 19 (12.1 %) |
| unit-observations inside at ground level / in a basement / on a roof | 550 / 151 / 185 of 7,632 (7.2 % / 2.0 % / 2.4 %); 267 of the 550 are on light-building hexes, some of them rubble by then |
| prone share of the inside unit-observations | 680 of 701 (97 %) |
| length of a stay inside (58 stays) | median 7 unit-observations (3.5 rounds), 24 stays ≥ 10 (5 rounds), longest 36 |
| move decisions of a unit inside / in a basement | 340 of 3,830 (8.9 %): **305 of them offer the stay only** (all 73 in a basement, 232 of 257 prone on the ground floor) |
| ... of a unit standing inside | 10 (0.26 %), 7–55 destinations; 7 of the 10 are on light-building hexes and may be rubble states |
| firing phases with a unit inside or in a basement | 635 of 3,546 Downtown fire states (17.9 %) |
| ... with a unit on a roof | 174 (4.9 %) |

Why the stay only: Java's RL list drops every path with a step in a building hex where the mover's weight +
10 plus the mass of the units in the hex — **the mover itself at its own hex** — exceeds the current CF
(`getMassOfAllInBuilding`, BotClient.java:753-770). Getting up is a step in the start hex. A unit inside is
therefore locked in (stay or get-up only) wherever twice its weight + 10 > CF: Locust (50) in light and medium buildings, UrbanMech
(70) the same, Preta (100) and Trebuchet / Hunchback (110) in everything but hardened. A unit with jump MP left after getting up is not locked in
(correction 2026-12-14): the Jenner (80) gets the stay alone in 9 of the 74 such hexes and jumps out of the other 65, as the collapse filter reads only
the landing hex of a jumping path ([bridge-fields entry](2026-11-29-bridge-fields-and-breach.md), finding 3). This is
the bridge's (and Princess's, PathRanker.java:531-573) safety filter, not a rule of the game: by the rules a
mek on the ground floor never brings the building down by its weight (`checkForCollapse` :96-269: a load
above CF on floor 0 collapses the basement only, and nothing when there is none). It is what produces the
class the MoveToContact entry measured (the scripted unit prone on one building hex ≥ 5 rounds in 31.7 % /
22.5 % / 13.3 % of Java's Preta / Locust / Trebuchet Downtown games, sim 0.1 % / 1.9 % / 0 %).

So in play the port is, in this order of weight: **(1) a skid ends inside and the unit lies there, usually
for the rest of the game, and is shot at there** (the skid, the basement roll, the stay-only list, fire at
and from a prone unit inside: 18 % of firing phases); (2) roofs, which exist in the sim already and are
wrong in line of sight and absorption (5 % of firing phases); (3) the rare unit that can move again from
inside (0.9 % of decisions offer more than the stay). Walking into a building, the entry roll and wall damage
on a chosen path, and floors above the ground are (3) or do not occur at all.

## 2. The Java rules, ranked by measured frequency

Line numbers: megamek `ce1c938d5f`, paths under `megamek/src/megamek/`. "Read" = read for this document;
"note" = from the saved helper notes with the anchor line confirmed by search, body not re-read.

| # | Rule | Java | Frequency (corpus / records) | |
|---|---|---|---|---|
| 1 | **Skid into a building**: next elevation `min(current altitude, roof)`; charge damage to the building `ceil(tons / 10 × (hexes moved − 1))`, `ceil(tons / 10)` to the unit on one location; unit placed inside; others at that level displaced; basement roll; `checkBuildingCollapseWhileMoving`; CF 0 → the building comes down at once | `TWGameManager.processSkid` :4171; building part :4655-4726 | 53 of 55 arrivals inside; 8 of 75 Java skids in the skid fixture; the sim's stop "building" 4,324 of 13,834 failed skid rolls in 15,600 parity games | read |
| 2 | **Collapse filter of the RL list and of Princess's validation, own mass included** | RLBotClient.java:1705-1737, BotClient.java:753-770, PathRanker.java:531-573 | decides 305 of 340 decisions inside (stay only) | read; ported 2026-11-29 for roofs / decks |
| 3 | **Fire at / from a unit inside**: inside = `-basementDepth ≤ elevation < BLDG_ELEV` (`Compute.isInBuilding` :6328-6346); line of sight from hex level + elevation + height (prone 0), intervening building hexes block unless both units are inside the same building (`LosEffects` :960-977, 1248-1291; then +1 per hex / level, > 2 blocks, :862-863, 902-905) | LosEffects.java | 635 fire states; today's sim differs in line of sight on 118 weapon entries in 35 of them | note |
| 4 | **Absorption**: `ceil(phase CF / 10)` off every cluster of a hit on a unit inside, not when the attacker is in the same building, not when the unit "sticks out" (`relHeight ≥ hex.ceiling()`, absolute against relative, so right only on level-0 hexes — all of Downtown); the building takes what it absorbs; phase CF is the CF at the start of the phase, building damage applies at phase end | WeaponHandler.java:1157-1161, 1617-1619, 1684-1713; `IBuilding.getAbsorption` :325-327; `applyBuildingDamage` TWGameManager.java:27777-27848 | every hit on a unit inside (same 635 states); a mek in a height-1 building sticks out (7 hexes) | note |
| 5 | **Basement**: rolled on first entry below the roof; a ground-floor load above CF collapses it, the unit falls in (elevation −depth, feet basements kick table, head basements punch table, extra d6 for facing); units in a basement are destroyed when the building collapses | Building.java:315-346; BuildingCollapseHandler.java:221-247, 290-378, 392-552 | 6 of 55 arrivals; 151 unit-observations; 73 decisions (all stay only) | read (:96-269), note (rest) |
| 6 | **Phase-end collapse with occupants**: CF 0 → hex to rubble; damage `ceil(phase CF × (floors − floor) / 10)` in 5-point clusters (ground floor takes most), punch table inside, units above ground fall; more than half the hexes gone → the whole building | `collapseBuilding` :392-552; `applyBuildingDamage` | ≥ 2 collapsed light hexes seen through "entering Rubble" rolls (11 rubble rolls in 157 games); not countable from the slim corpus | note |
| 7 | **Roof fire**: a mek on a roof is drawn at level + height of the building + 1; no absorption on a roof; an adjacent hex whose top equals the target's height gives horizontal cover | LosEffects.java:642-656, 1487-1525 | 174 fire states; 76 weapon entries in 64 states where Java has a line and the sim none (`F-roof`) | note |
| 8 | **Short-building cover**: a standing mek at `relHeight() == 1` in any building hex has horizontal partial cover (+1, partial-cover table; leg hits go to the building) | `WeaponAttackAction.targetInShortCoverBuilding` :764-784, ComputeToHit.java:693-707 | targets standing inside: 21 unit-observations (3 % of inside) | note |
| 9 | **Moves from inside**: `calcElevation` branches B / C with basement types; MP surcharge by type for a step that ends inside (light 1 … hardened 4, `calcMovementCostFor` :3019-3043; 4 MP per heavy hex in the records); entry roll and wall damage only when the step ends inside (`checkMovementInBuilding` Entity.java:8686-8770 bit 2; MovePathHandler.java:2452, 3501-3546; `passBuildingWall` TWGameManager.java:27522-27596: on a failed roll `ceil(CF / 10)` to the unit, no fall; always `ceil(tons / 10)` to the building; `rollMovementInBuilding` Entity.java:8773-8858: type +0 / +1 / +2 / +5, distance +1 … +6); none for a roof step or on leaving | as listed | 35 decisions with more than the stay (0.9 %); 3 "moving through … Building" rolls in 157 games | note; costs confirmed on the records |
| 10 | **Skid into a unit** (accidental charge: an unmoved unit rolls to avoid; else to-hit, charge damage, displacement, or the skid goes on through) | TWGameManager.java:4459-4654 | sim stop "unit" 124 of 13,834 failed rolls (0.8 % of games; Downtown Locust 45 of 2,000 games, BattleForce 2 Locust 16 of 600, every other BattleForce 2 cell 0); 1 displacement into a building in the corpus | read (end of block) |
| 11 | **Falls and standing up inside**: a unit inside keeps its elevation, one on a roof stays on the roof; fall height is reduced by the building height; no building modifier on the get-up roll | `doEntityFallsInto` TWGameManager.java:8916 ff., `doEntityFall` | 81 failed get-ups on Downtown, an unknown share inside | note |
| 12 | **Physical attacks**: a target inside can be hit only from inside the same building (PhysicalAttackAction.java:141-151); Princess evaluates a `BuildingTarget` instead (PhysicalCalculator.java:390, 423, 671); charge / DFA impossible (ChargeAttackAction.java:252-259, DfaAttackAction.java:312-314); physical damage on a unit inside is absorbed with no sticking-out test (TWGameManager.java:11726-11742 ff.) | as listed | adjacency with a unit inside: not measured; BACKLOG row "Physical attacks at a unit in a building" | note |
| 13 | **A miss damages the building** when the target is inside and the attacker within 1 hex | WeaponHandler.java:860-864, 1236-1257 | rare (range ≤ 1) | note |
| 14 | **Stacking**: a mek inside occupies one level, a mek on the roof another (`Compute.stackingViolation` :552-680, computed from the unit's start position); `isEnemyIn` (:723-745) is not building-aware | as listed | paths "through an enemy's building hex": part of the 116 Java-only roof / deck residual | note |
| 15 | **Princess**: collapse rule (ported); building hazard `current CF / 10 × P(fail)` per non-jump step in a building hex, roof steps included (BasicPathRanker.java:1531-1555, called :1481); her expected damage does not subtract absorption (WeaponFireInfo.java:440); leveling target (Princess.java:2976-3016); her own unit inside | as listed | hazard: every Princess path over a roof (Locust / UrbanMech on CF 40); leveling: Downtown long-range decisions (MoveToContact entry, limit 1) | read (hazard), note |
| 16 | **RL bridge**: per-unit `elevation` (ObservationBuilder.java:543), hex terrain string with `bldg_basement_type` once rolled (:413-414), per-step `elevation` in `path_steps`; **no current CF**, no in-building flag; `has_los` per move from the static table of standing meks on hex floors (LosLookupTable.java:44-46); `inject_state` seats a unit on the roof only (RLBotClient.java:2547-2575) | as listed | — | note; fields confirmed on the raw records |

## 3. What the sim has today (master `5e153e9`)

No unit elevation: `unit.py` has no such field; every rule derives it from the hex. Two subsystems disagree.

| Rule | Sim | Where |
|---|---|---|
| Where a unit on a building hex is | **movement, melee, jumps, skid, Princess long-range: on the roof**; **line of sight and fire: on the hex surface + 1, standing or prone** | `los._mek_elevation` los.py:691 (roof) vs `los.los_height` :875-895 (surface + 1; "Not ported", pinned by `test_water_cover.py::TestRoofUnchanged`); `melee._base_level` melee.py:45; `princess_physical._abs_height` :149; `princess_longrange.unit_elevation` :192, `jump_elevation` :501, `standing_level` :513; jump start `board._bldg_roof` movement.py:2160 |
| Skid into a building | stops in the hex before; Java's two damage amounts applied (`stop = "building"`) | game_movement.py:441-454 (`_skid` :295) |
| Skid into a unit | stops in the hex before, no charge (`stop = "unit"`) | game_movement.py:432-440 |
| Step onto a building hex | roof if the rise is ≤ 2, else impassable; refused when tonnage > CF; a backward step needs no elevation change; no entry roll, no wall damage | `_step_target` movement.py:1674-1730 (:1700-1703); `_hex_mp_cost` board.py:298; cost tables per hex, building height added to the level, board.py:336 (`_build_cost_tables`), :679 (`_rebuild_cost_entries`); game_movement.py:198 |
| `calcElevation` | ported for the stacking test only, never stored; branch C (basement) missing | `_calc_entering_building_elevation` movement.py:1978; `_building_allows_stacking` :2042 |
| Collapse filter | Java's, own mass included, on the one path kept per end state | `_rl_will_building_collapse` movement.py:993; Princess `will_building_collapse` princess_paths.py:427 |
| Absorption | `ceil(CF / 10)` off every `apply_damage` call on **any** unit on a building hex (roof included), from the current CF, building damaged at once; the collapse result is ignored | firing.py:1239-1248 |
| Collapse | `Board.collapse_building` turns the hex to rubble and rebuilds costs; **occupants untouched** (no damage, no fall); no basements; no phase-start CF | board.py:652-677 |
| Line-of-sight table | precomputed for standing meks on hex surfaces; other heights through `effects()` and a cache keyed by (hex, absolute height) pairs; lazy table after a collapse | los.py:937-1028 (`_state_cache` :956), `LazyLosTable` :1030 |
| Path search | node = (hex, facing, run-blocked); elevation change read from `elev_diff_table` by hex; the compiled module takes the same tables | `_facing_bfs_deque` movement.py:1217; `_pathfind.c` :138 (`elev_diff`, `bldg_cf`), :178-182; fingerprint over `_pathfind.c` + `movement.py` + `board.py`, pathfind_source.py:33 |
| Princess building hazard | not ported (no hazard term in `sim/princess*.py`) | — |
| Observation | building height plane (`bldg_elev / 15`), LOS / cover planes from the hex table; no unit elevation, no CF | observation.py |

Consequence for the design. Because a unit gets inside only by a skid, a displacement or a fall, **a path
that starts on the street or on a roof never has a step inside** (confirmed: 0 of the 17,103 ground steps from
the street or a roof onto a building hex in the records). The path search needs an elevation in its node only for a unit that *starts* inside — 35 decisions
in 3,830 that offer more than the stay. That search can be a separate Python routine, entered when
`unit.elevation` is below the roof; the default search, its cost tables and the compiled pathfinder keep
their node layout. `movement.py` and `board.py` edits still change the fingerprint (a rebuild, not a change
of the C source).

## 4. BattleForce 2 separately

BattleForce 2 has no building: pavement, one bridge hex (2,6) over water, depth-1 and deeper water. Nothing
of sections 1–3 but the collapse filter (ported) and the skid into a unit reaches it.

**Outcome level** (accepted parity table, recorded 2026-11-28 on `55be2c4`; the later ports changed no
BattleForce 2 verdict in their own gate readings):

| Group | Status | |
|---|---|---|
| Princess arm, all six units | **A** (no quantity flagged; largest gap Trebuchet LOSS −5.8, z −1.7) | the arm the scoreboard cells are |
| both scripted, five units | A | |
| both scripted, UrbanMech | B: CAP +6.2 (z 2.59, at the bar) | hull-breach candidate and line of sight to a prone unit in water |
| Princess, Jenner parked at (3,13) | B: LOSS −12.0 | Princess's reply to a parked unit; not a board rule |

**State level** (corpus, 3,330 played BattleForce 2 move decisions, 10,108 fire states):

| Mechanism | States | Share | What it is |
|---|---|---|---|
| mask exact today | 2,802 | 84.1 % | |
| `M-superset` (sim-only) | 336 | 10.1 % | end states Java's one path per node loses (its path went through water and may no longer run, or over the bridge); 2,614 (hex, facing), 7.8 per affected decision; **legal moves under the rules**, by design of `_search_outputs` (movement.py:540) — *corrected 2026-11-30: Java's engine finds 1,239 of the corpus's sim-only `M-superset` moves illegal (runs into water) and 736 `M-bridge-entry` / `M-deck` moves (deck to water); BACKLOG U5 row, docs/sim-status.md* |
| `M-bridge-entry` rest (sim-only) | 108 | 3.2 % | the bridge-run rule is ported; the rest is the same path-identity cause on paths over the bridge (564 (hex, facing)) |
| `M-pilot-out` (Java-only) | 46 | 1.4 % | harness artefact: Java enumerates for a woken client copy; not a sim difference |
| `M-deck` | 41 | 1.2 % | steps off the deck into the water ahead — *verified 2026-11-30: illegal in Java (calcElevation / isElevationValid, MoveStep.java:3726)*, path identity |
| `M-under-bridge` | 3 | 0.1 % | duel placements only; never reached by a move in 310 played games |
| exact without `M-pilot-out`, `M-superset`, `M-bridge-entry`, `M-deck` | | 99.6 % | |
| value level: another success probability on a shared variant (`M-prob`) | 680 | 20.4 % | the path a variant carries (skid checks, water rolls); sim higher and lower equally often |
| value level: another (MP, hexes moved) at a shared end state | 725 | 21.8 % | same cause |
| `F-breach` (suspected hull breach) | 475 fire states | 4.7 % | Java rules a weapon, sinks or the unit out after the unit was prone in water; 685 entries; the cause of 160 fire-plan differences |
| `F-underwater` | 19 | 0.2 % | declared |
| skid into a unit | 16 of 600 Locust games; 0 in every other cell | | |

So the BattleForce 2 residue is three things. (a) **Path identity** — which one path Java keeps per end
state — at mask level as sim-only moves in 13 % of decisions (few per decision, all legal by the rules) and
at value level in the fall-risk number of 20 %. It is the same open item on every paved board (row 9 of the
corpus entry: "large (open): exact queue order of both passes"); the buildings port does not touch it, and
nothing in the gate reads it as an outcome difference. (b) **Hull breach** — the one rule known to change who
can fire on this board, and the attributed cause of the one flagged group; unverified until the bridge
reports it. (c) **Small list items** at the bridge (1.2 %).

**Can BattleForce 2 go to the box before the buildings work? Yes.** Options:

| | Fixes first | Agent-hours | Earliest | For / against |
|---|---|---|---|---|
| R0 | none: retrain on master as it is | 0 (+2 for the gate re-read on master) | when the open-board queue drains | six Princess groups A; breach, the superset and the fall-risk numbers stay declared. A later breach port changes the board's dynamics and makes the cells stale |
| **R1** (recommended) | **paved batch**: hull breach (bridge field, collection, port); the deck residual read and fixed or declared; skid into a unit ported or declared for good; gate re-read and hash references | 16–28 (two agents in parallel: 1–1.5 days) | about when the open-board queue drains (~1.5 days) | one batch, then BattleForce 2 is frozen: every later buildings step must leave the BattleForce 2 game-hash cells IDENTICAL, which the hash gate checks. Follows the standing rule "batch sim updates, retrain once" |
| R2 | R1 + path identity (the RL list as Java's one search) | + 10–16, open-ended | unknown | not recommended as a gate: no outcome evidence, and the superset's moves are legal under the tabletop rules (the long-term goal) |

R1 depends on the user items U3 and U4 below (superset declared; skid into a unit in or out). If the box
would otherwise idle, R0 with the breach port queued as a known re-run of 6 cells is the fallback.

## 5. Observation / action impact — the user's decisions

Nothing here is decided by this document.

| # | Item | Options | Recommendation |
|---|---|---|---|
| U1 | **The lock-in of a unit inside** (stay only wherever 2 × weight + 10 > CF) is Java's *bridge filter*, not a game rule | (a) port it as Java's harness has it: the sim matches the oracle, a skid into a building usually ends the unit's game; (b) drop own mass from the filter for a unit below the roof, in the megamek bridge **and** the sim (a harness change on both sides, pinned on new Java records): the unit can get up and walk out, which the rules allow | (a) now — the validation rule is Java's output, and the corpus and gate are recorded under it; (b) as a later, separate harness decision (it also changes what Princess's unit does only if `PathRanker` is edited, which is upstream code) |
| U2 | **A per-unit "where am I" feature**: elevation relative to the hex (roof / inside / basement) for the RL unit and the enemy. Today the policy cannot tell a unit on a roof from one inside; with the port the two differ in what can shoot whom and in whether the unit can move | (a) none; (b) two base features per unit (inside flag, elevation / 15); (c) a channel (unit level plane) | (b), tested as an arm on Downtown after the port (standing rule: new features are tested as arms). Changes the observation shape: Downtown-only arm, or zero elsewhere |
| U3 | **Per-destination planes on building hexes** — `has_los` / cover / fall-risk values change because the unit is drawn where Java draws it (roof height, prone inside) and because the entry roll enters the success probability for a unit inside | no option: the values follow the rules port; stated so the retrain is read as "values changed on Downtown" | — |
| U4 | **Building state the agent cannot see**: current CF (falls with every absorbed hit and every skid), rubble after a collapse, basement type | (a) keep the static height plane (stale after a collapse unless the board planes are rebuilt — check); (b) add a CF plane (`current CF / 120`) | (b) deferred; first make sure the existing planes follow a collapse (part of step B5) |
| U5 | **The RL list as a superset of Java's on paved boards** (`M-superset`: 10 % of BattleForce 2, 5.9 % of Downtown decisions offer a few legal end states Java's one-path search loses) | (a) declare and keep counted; (b) make the list Java's search alone (10–16 h, changes the mask on both boards) | (a) — the director decided the opposite way for the collapse filter because there the extra moves were mostly *not* Java-legal; here they are rule-legal. Decide before the BattleForce 2 hand-over |
| U6 | **Skid into a unit** (accidental charge) | (a) port in the paved batch (8–10 h); (b) declare permanently (0.8 % of games; Locust only on BattleForce 2) | (a) if R1 is taken — it is also how a unit is pushed into a building (1 of 55 arrivals) — else (b) |
| U7 | **Action space** | no change is needed: climb mode stays on, no "enter the building" action exists in Java's list either | — |
| U8 | **Reward**: `cover_requires_los` and the cover term read hex terrain; a unit inside has absorption, not woods-style cover | leave | leave; note in the entry of the retrain |

## 6. Staged plan

Every step: Java-pinned in both directions on stored states, corpus mechanism totals lowered in
`tests/test_java_corpus.py` in the same commit, `docs/sim-status.md` row updated, game-hash check stating
which cells may change. Megamek changes are made in a megamek worktree, never the main checkout; they add
observation fields and test hooks, no stock behaviour.

### Paved batch (BattleForce 2 hand-over)

| Step | Content | Files | Pinned by | Moves | Hours | Parallel |
|---|---|---|---|---|---|---|
| P0 | Decisions U5, U6; gate re-read of the BattleForce 2 groups on master from the kept Java records (sim side only, minutes) | — | `outcome_parity.py gate` | baseline | 2 | — |
| P1 | **Hull breach.** Bridge: `breached` per location / mount in the unit observation and the breach roll in the roll log (megamek worktree). Collect prone-in-water duels and re-collect a BattleForce 2 slice. Port `breachCheck` / `breachLocation` (TWGameManager.java:23302-23440, called :8395-8435; TWDamageManager.java:1149): roll on damage to a submerged location, at once without armor on entering water; breached mounts cannot fire, sinks and jets lost, crippled status | megamek `ObservationBuilder`, `RollLog`; `sim/unit.py`, `firing.py`, `game_combat.py`, `game_movement.py`, `heat` code; corpus ingest | new fixture of breach states; corpus `F-breach` 1,040 → 0 expected, `F-plan-follows` 269 → ~110; gate group `dual__urbanmech__battleforce2` | BattleForce 2 and Downtown (water at (7,7)); open boards IDENTICAL | 10–14 | with P2, P3, B0, B1 |
| P2 | **Deck residual**: read Java's branch for steps off the deck into the water ahead, port or declare with count | `movement.py` | corpus `M-deck` 784 in 48 states; `legal_list_states` fixture | BattleForce 2 only | 3–4 | yes |
| P3 | **Skid into a unit** (if U6 = port): avoid roll of an unmoved unit and its later turn, to-hit, charge damage both ways, displacement, the skid going on | `game_movement.py`, `melee.py` (charge damage), `game.py` (turn order) | new Java collection: scripted head-on skids (bridge: nothing new, the roll log has the charge); `test_skid.py` exclusions | BattleForce 2 Locust, Downtown | 8–10 | yes |
| P4 | Re-record both hash references once (authorised batch re-record), gate read on master, sim-status, hand-over note | `tests/data/game_hashes*.json`, `parity_accepted.json` | — | — | 2–3 | after P1–P3 |

**(a) Earliest BattleForce 2 hand-over: after P4 — 17–23 agent-hours without P3, 25–33 with it; two or
three agents, 1–1.5 days.** Under R0: now.

### Buildings (Downtown hand-over)

| Step | Content | Files | Pinned by | Moves | Hours | Parallel |
|---|---|---|---|---|---|---|
| B0 | **Bridge and corpus groundwork** (megamek worktree): per building hex current CF, basement type, basement-collapsed and rubble in the observation; `inject_state` seats a unit inside at a given elevation and sets a hex's CF and basement type; roll-log records for the basement roll and collapse damage. Slim corpus keeps the building state per observation (re-ingest the 26 raw games; the 132 `topup` Downtown games have no raw record: re-collect ~130 games). New all-hex Downtown probes for a **Locust and an UrbanMech** (today's probes are a Jenner and a Trebuchet, which can walk onto no roof) and inside placements on every building hex | megamek `ObservationBuilder`, `RLBotClient`, `RollLog`; `tests/sim_validation/corpus.py`, `tools/validation/java_corpus.py` | — (it is the instrument) | nothing in the sim | 8–12 (+ ~2 h JVM collection) | with B1, P1 |
| B1 | **Unit elevation as state, behaviour unchanged**: `Unit.elevation` (Java's meaning: above the hex surface), set wherever a position is set (roof on a building hex as today, deck, −depth); one `Board` helper replaces the six hex-derived readings of section 3; `Game.clone`, snapshots, `reconstruct_unit`, `corpus.rebuild_unit` carry it | `unit.py`, `board.py`, `los.py`, `melee.py`, `princess_physical.py`, `princess_longrange.py`, `game*.py`, `tests/sim_validation/reconstruct.py` | game-hash IDENTICAL on all 37 + 8 cells in both pathfinder forms; corpus totals unchanged | nothing | 6–8 | first; unblocks B2, B4 |
| B2 | **Skid into a building, basement, the unit inside lies there**: `processSkid` :4655-4726 (placement inside, displacement, basement roll in Java's dice order, basement collapse and the fall into it, CF 0 collapse at once); get-up and stay for a unit inside under the collapse filter (already Java's); Princess's unit inside handled as Java's Princess does with an empty validated list (to read) | `game_movement.py`, `board.py` (basement type, current CF per hex), `game_psr.py`, `movement.py` (start inside: stay / get-up only until B3; a unit with jump MP left after getting up, the Jenner, also gets its jumps out, as Java's filter reads only the landing hex), `princess_paths.py` | `test_skid.py`: the 8 building cases of the 10 excluded replay to Java's state; corpus arrivals (53 skids) replayed on Java's dice from B0's records; `M-inside` stay-only decisions | Downtown only (hash: BattleForce 2 and open cells IDENTICAL) | 10–14 | after B1; with B4 |
| B3 | **Moves from inside**: `calcElevation` with branch C and basement types; a Python search for a start below the roof with the elevation in the node (default search and `_pathfind.c` untouched); surcharge by type; entry roll in the success probability and at execution with wall damage (`passBuildingWall`); jump out, same-building rule (the Jenner jumps out of 65 of the 74 hexes that lock a walker in, so a unit that can jump is not stay-only); **backward step onto a roof from the ground** (Java-legal, :3170-3179) | `movement.py`, `game_movement.py`, `board.py` | corpus `M-inside` 12,605 in 98 states → pinned rest; `M-building` Java-only part (160); B0's inside probes both ways | Downtown only | 14–20 | after B2 |
| B4 | **Fire with a unit inside or on a roof**: heights from `unit.elevation` (prone inside = level, roof = level + height + 1); intervening-building rule and the same-building case; cache key of `LosTable.effects` carries the inside flag; absorption only below the roof, not sticking out, not from the same building, from the phase-start CF, building damage at phase end (BACKLOG rows "Building absorption from the CF at phase start", "A building takes the damage of a leg hit on partial cover"); short-building cover; miss within 1 hex; physical attacks at a unit inside (BACKLOG row) | `los.py`, `firing.py`, `game_combat.py`, `melee.py`, `princess_physical.py`, `reach.py` / `reply.py` readers of the table | corpus fire states with a unit inside (635) and on a roof (174): `M-inside` fire 118 → 0, `F-roof` 76 → 0; new hold duels with a unit injected inside / on a roof in `fire_exchange.py` (B0) replayed on Java's dice; `TestRoofUnchanged` rewritten | Downtown only | 14–18 | after B1; parallel to B2 / B3 |
| B5 | **Collapse with occupants**: phase-end `applyBuildingDamage`, `collapseBuilding` damage by floor and falls, rubble entry roll (`checkRubbleMove`, absent today), more than half → whole building; observation planes follow a collapse | `board.py`, `game.py`, `game_psr.py`, `movement.py` (rubble roll in the probability), `observation`/`env` plane rebuild | Java collapse duels (B0's CF injection) on Java's dice; corpus "entering Rubble" states once the corpus keeps board state | Downtown only | 8–12 | after B2 |
| B6 | **Roof residue**: jumps off a roof from the real elevation (`M-roof-jump` 1,878 in 27 states, 21 of them probes); `M-building` sim-only "run via / to a building, not enumerated by Java" (1,342 in 94 Locust states, cause unread — B0's Locust probe is the instrument); Princess building hazard term | `movement.py`, `princess.py` | corpus totals; Locust / UrbanMech probes; `test_princess_candidates.py` Downtown pins | Downtown only | 8–12 | after B1; any time |
| B7 | **Princess at buildings**: decoration search into buildings, her own unit inside in the long-range lists, the leveling target (needs fire at a building: large, likely stays declared) | `princess_longrange.py`, `princess_paths.py`, `firing.py` | `test_princess_longrange.py` Downtown pins (10 lists + decisions left out) | Downtown only | 10–16 without leveling | optional before hand-over |
| B8 | Hash references re-recorded once for the Downtown cells (BattleForce 2 / open cells must check IDENTICAL against P4's), gate read of the eleven Downtown groups against re-collected Java records where the bridge changed nothing in play, per-step timing on Downtown, sim-status, hand-over | references, `parity_accepted.json` | — | — | 4–6 | last |

Critical path B1 → B2 → B3 (30–42 h); B0 and B4 run beside it, B5 after B2.

**(b) Earliest Downtown hand-over: after B0–B5 and B8, with B6 / B7 declared by count if the six Princess
groups read A — 64–90 agent-hours; with three agents about 4–6 days after B1 starts.** The Downtown gate
today (the MoveToContact entry's reading of the final code; the accepted table itself predates that port and
is re-read in P0): Princess Trebuchet / Hunchback / Locust / Jenner / UrbanMech A, Preta B (DRAW −10.7, LOSS
+8.8: the missing class of section 1); both-scripted Hunchback, Locust, Preta, Trebuchet B (the sim stalls 7–17 points
less than Java — the candidate named in the table is "where the skid port stops short"), UrbanMech B (+6.3,
open). The plan's test is those five B groups: B2 alone should move them, because the missing class is the
unit lying inside.

Order across the two batches: P0 now; P1, P2, (P3), B0, B1 start together; BattleForce 2 goes out at P4;
B2–B5 follow under the constraint that the BattleForce 2 and open-board hash cells stay IDENTICAL.

## 7. Risks, and what stays unported after the plan

- **Dice order.** The basement roll (2d6) is made inside the skid, after the collision damage and the
  displacement and before the collapse check; a basement fall adds a facing d6. One roll out of order shifts
  every later die of the game. B2 is pinned only if B0's roll log carries these rolls; without them the
  replay tests can check end states, not the stream.
- **The slim corpus has no board state.** Current CF, rubble and (outside the 26 raw games) basement types
  are not in it, and current CF is not in Java's observation at all. Two of the "standing inside" states of
  the corpus are a unit on rubble; an unknown part of the 267 unit-observations on light-building hexes is
  too. Until B0, any comparator on inside states reads the static board. This is also why collapse frequency
  is not given above.
- **Frequencies come from scripted play** (first paragraph). A trained Downtown policy may skid far less; the
  lock-in then matters mostly through Princess's own skids (390 of 13,834 failed skid rolls in the parity
  games were hers).
- **Per-step speed on Downtown.** The lazy line-of-sight table is rebuilt after every collapse and the state
  cache grows with distinct heights (prone inside, roof heights 1–15); phase-start CF bookkeeping and the
  inside search are small. The skid port already cost paved boards 1.25–2.4× before the speed work. B8 times
  it; a regression is fixed output-identically afterwards, under the hash gate.
- **The line-of-sight table and its true-height cache.** A unit inside has its own building around it:
  absolute height alone does not say whether neighbouring hexes of the same building block (they do, unless
  both units are inside the same building). The cache key needs the inside flag and, for the same-building
  case, the building identity; `reach.py` and `reply.py` read the flat table for standing meks on hex
  surfaces and stay approximate for roofs unless they are moved to `effects()`.
- **Compiled pathfinder.** No change of `_pathfind.c` is planned; every `movement.py` / `board.py` edit
  changes the fingerprint and needs a rebuild on the box before a run (`MEGAMEK_EXPECT_COMPILED_PATHFIND=1`
  makes a stale build fatal). If B3's inside search were pushed into the shared search instead, the node
  packing, Java's queue order and the C module would all change — avoid.
- **One path per node.** List identity on paved boards stays as it is: `M-superset` (962 states), `M-prob`
  (2,567), `M-variant` (2,121), `M-path` (12,341) are not addressed. The inside search adds a second place
  where Java keeps one path per end state; with 35 decisions it is pinned by count, not solved.
- **Stays unported after the plan** (declared, counted): floors above the ground and below the roof (never
  reached: 0 unit-observations); climb mode off; infantry rules; armored buildings, gun emplacements, walls,
  hangars (none on Downtown); the leveling target and fire at buildings; underwater weapon rules; the unit in
  the water under the bridge; ejection landing in a building; the `calcElevation` formulas on hexes above
  level 0 (they mix absolute altitude and relative elevation — exact on Downtown, where every hex is level 0,
  unverified elsewhere); fire and smoke.
- **Not verified here** (marked "note" in section 2): bodies of the fire, absorption, collapse-damage, fall
  and physical-attack rules were not re-read; their anchors were. What Java's Princess does when her
  validated list is empty for a unit locked inside was not read. The cause of the 1,342 sim-only Locust
  entries of `M-building` is unread.

## Corrections to earlier notes

- [Java state corpus entry](2026-11-29-java-state-corpus.md), mechanism 1, "verified for entry: a mek
  entering a building hex from ground level in climb mode takes the floor (MoveStep.java:3168-3178)": **not
  so.** Those lines set the altitude used by the movement-possible tests; the step's elevation is the roof,
  and a rise above 2 is illegal. No unit in the corpus walked in from the street (0 of 55 arrivals; 0 legal
  of 2,730 steps onto buildings of height ≥ 3). Mechanism 10 ("Java enters at floor level") inherits the
  error; its Java-only part is explained by the backward step onto a roof.
- Section 1 above, "locked in" (2026-12-14): the Jenner is not locked in; it jumps out of 65 of the 74 hexes where
  its own mass twice + 10 exceeds the CF ([bridge-fields entry](2026-11-29-bridge-fields-and-breach.md), finding 3).
  Only the Locust and the UrbanMech (2 jump MP, spent getting up) are stay-only there among the jump-capable units.
- Saved helper notes of the paused scoping (`runs/scoping/units-inside-buildings/`): the combat-rules note's
  "if the building is taller than `maxElevationChange`, they enter at ground level (2431-2434)" holds only
  for a step that starts inside a lower building hex, never from open ground. The movement note's "inside to
  an adjacent hex of the same building pops the mek onto the roof" holds only when the unit's hex has no
  basement (two thirds of rolls); with a basement it stays inside. The sim map's line numbers were for
  `batch-integration`; master's are in section 3.
- `M-inside` is no longer the largest residual of the RL list by decisions: after the own-mass fix it is
  inexact in 98 of 340 inside decisions (63 in play), behind `M-superset` (220) and `M-building` (149) on
  Downtown. Its weight is in the trajectories the sim never reaches (section 1), not in the mask comparison.

## Addendum 2026-12-01: the two illegal classes of the U5 audit fixed (branch `rl-list-legal`)

The legality audit (2026-11-30, `tools/validation/path_legality.py`, megamek `rl-path-judge`) found 1,975 sim-only
RL-list moves of the Java state corpus illegal in Java's engine. Both causes are fixed, following Java:

- **Run into water** (1,239). Java's first-step amnesty (MoveStep.java:2329-2338) is for the path's first
  `MoveStep` (`isFirstStep`, :824-840): a turn before the step is a step. The default search gave it to the
  first *hex* step whatever turns came before (`_facing_bfs_deque`, `not path`), so a turn + a step into water
  past walk MP was offered (MoveStep.java:692-706 run prohibited, :2137 no RUN). Java drops such a path after
  its search (`isMoveLegal`), and the Java-order search's records already carried the rule. Fix: the rule on
  both searches' records in `_search_outputs` (`movement._runs_into_water`; a filter on the outputs, outside the
  C-mirrored search -- exact there, since no legal run path ends where an illegal one does). Where the best
  Java-order run path of an end state is such a path, the default search's best run path is read too (`lost`)
  so no Java run variant goes missing for it. This fallback is not a rule of Java's: it compensates for the
  sim's emulation of Java's queue (the Java-order search), which is not Java's at every water hex, so its best
  path to an end state Java reaches legally can be an illegal one.
- **Deck to water** (736). From the BattleForce 2 deck (2, 6) into (2, 5) / (2, 7): `Entity.calcElevation`
  (Entity.java:2459-2476) puts the unit at elevation 0 in the water, `isElevationValid` refuses it
  (MoveStep.java:3726), and Java's `MovePathLegalityFilter` (MovePathLegalityFilter.java:79-80) drops the step
  *in the search*, before it is queued -- in the RL list's `LongestPathFinder` (LongestPathFinder.java:87-95), in
  Princess's candidate paths and in her `PathDecorator` (PathDecorator.java:174-181); her long-range
  `DestructionAwareDestinationPathfinder` uses `MoveLegalityIndicator` instead and is left alone. Fix: the
  searches step on `movement._search_cost_table` -- the board's cost table with those steps at -1 (no step),
  from `_deck_water_steps` (Java's formula, per terrain generation); the board's own table is unchanged.
  `_pathfind.c` is unchanged (it reads the table it is given), so both forms are identical by construction
  (rebuild only: movement.py is in the fingerprint). Where: inside the search, because that is where Java's rule
  acts; a filter after it would let the illegal step claim nodes Java never gives it.

**Checks.**
- `tests/test_rl_list_legality.py`: illegal totals 1,239 / 736 -> 0 (pinned by hand); every move of every
  fixture state (RL list, all variants) and every Princess candidate path keeps both rules (new test, seeded
  controls). The judge re-run on the fixed tree (census / build / run / analyze, both corpus sets): **13,224
  sim-only moves of `M-superset` / `M-bridge-entry` / `M-deck` in 1,566 states, every one legal in Java** with
  Java's MP, end state, hexes and probability; every state reproduced, all 608,260 Java control paths accepted,
  every seeded-illegal control refused.
- Java's list against the sim's on every paved-board move state of the corpus (24,935: BattleForce 2 13,901,
  Downtown 11,034; scratch scan, base `9ec7981` vs fix): Java-only (hex, facing) BattleForce 2 11,891 -> 11,838,
  Downtown unchanged; Java-only variants 18,249 -> 17,712 / 206,104 -> 206,089; shared variants with Java's path
  and probability +23,854 / +13; sim-only (hex, facing) 9,613 -> 8,600 / 126,558 -> 126,425. **Not every Java
  move kept**: 15 newly Java-only (hex, facing), all in one state recorded three times
  (`ce1c938d5f/water/bridge_deck.json.gz` obs 0 / 2 / 5: a Locust *under* the bridge, (2, 6) at elevation -1,
  state class `under-bridge`, which the sim seats on the deck; 5 end states that the sim reached only on sim-only
  variants before -- the Java-order search's tie at those nodes now keeps a path that turns in the start hex
  first, which the own-mass collapse filter drops; `M-deck`'s path identity), and 5 newly Java-only
  variants in 2 prone-Locust states (the end state kept at another (MP, hexes), the same tie order). Open:
  BACKLOG "Java-order search ties at the BattleForce 2 deck".
- `tests/test_java_corpus.py` (re-pinned, totals by hand): `M-deck` 91 -> 7, `M-superset` 668 -> 608,
  `M-bridge-entry` 79 -> 65, `M-variant` 1,107 -> 1,033, `M-prob` 2,491 -> 2,256, `M-path` 10,205 -> 9,807;
  `M-under-bridge` 1,244 -> 1,256 (+12, the declared boundary: the sim's unit on the bridge hex is on the deck,
  Java's is under the bridge; Java's list there has no step into the water beside it either, the cause is the
  same tie order plus the collapse filter; its Java-only (hex, facing) 8 fewer). No class's Java-only mask grew.
- `tests/test_legal_list_fixes.py`: on-deck states exact 30 -> 71 of 78 (sim-only 630 -> 17, Java-only 33 ->
  10); bridge mask sim-only 1,994 -> 1,915 (Java-only 2 unchanged); ruled-out bridge end states listed 12 -> 2;
  the plain reading of `_search_outputs` carries the new rules.
- Princess (her candidate paths share the search): `test_princess_candidates.py` BattleForce 2 ranked sets all
  Java's (33 -> 35 of 35), her pick first 23 -> 25; `test_princess_hazard.py` BattleForce 2 decisions with every
  rank exact 88 -> 99; `test_princess_longrange.py` Preta decorations 2 -> 0 differing, 3 more decisions with
  Java's unit paths.
- Game-hash gate (references not re-recorded; both pathfinder forms give the same digests): `game_hashes.json`
  65 of 296 games differ, in 15 cells -- `hbk_bf2` 5, `hbk_downtown` 2, `jenner_bf2` 4, `jenner_bf2_jumpaction` 4,
  `jenner_bf2_reply` 4, `jenner_downtown` 1, `jenner_downtown_sprint` 2, `locust_bf2` 8, `locust_bf2_1v2` 6,
  `locust_bf2_sprint` 8, `locust_downtown` 2, `preta_bf2` 5, `preta_downtown` 4, `treb_bf2` 5, `treb_downtown` 5;
  `game_hashes_long.json` 20 of 64 in 4 cells -- `locust_bf2_long` 6, `jenner_bf2_jumpaction_long` 6,
  `hbk_downtown_long` 3, `locust_downtown_long` 5. BattleForce 2 and Downtown only; no open-board cell changes
  (no water on them: `_runs_into_water` and `_deck_water_steps` have nothing to act on). `test_game_hash.py`'s
  reference cases and its tie-break controls (they replay `locust_bf2` seed 1000) fail until the references
  are re-recorded after review.
- Parity gate (`outcome_parity.py gate --workers 4`, compiled, 25,000 sim games, 386 s; accepted table not
  re-recorded): no MOVED, NEW or UNATTRIBUTED group; the four KNOWN Downtown groups unchanged within 1 point.
  **BRANCH (1): `dual__hunchback_v_hunchback__citydowntown`** -- DRAW no longer flagged: gap -10.5 against the
  accepted -10.7 (+0.2 points, toward Java), z -2.5 against the 2.58 bar. Cause: the group sat on the bar; the
  water-run rule changes the scripted Hunchbacks' lists at Downtown's two water hexes (the `hbk_downtown`
  hash cells differ: 2 of 8 short, 3 of 8 long games), new trajectories move the gap by 0.2 points. Not a
  change of the draw mechanism (the KNOWN Downtown building / skid rows). Re-record after review.
