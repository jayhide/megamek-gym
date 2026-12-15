# Units and buildings, step B2: a skid into a building, the basement, a unit inside

> **Bottom line** — *Buildings B2: skid into a building, basement, unit inside* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's skid into a building, basement rules and a unit's stay inside reproduce Java's records on Java's dice?
> **A:** Ported, exact: 53 skids into a building, 254 stay-only lists and 243 moves inside, and 6 skid-into-unit building cases match. Moves out of a building left to B3.

Date: 2026-12-01 · Status: **concluded: ported; exact on Java's dice on every compared arrival and decision inside**
(game-hash and gate readings below; nothing re-recorded)
Git: megamek-gym branch `buildings-b2` = `skid-into-unit` (`b28da46`) + `unit-elevation-merged` (`006aaf1`), merge
`e276679`, port `0957c23` and after; Java read at megamek main `0f4d8ec25c` (read only). No new Java collection.

Step **B2** of the [buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md) (rows 1, 5, 11;
user decision U1 (a): the collapse filter's stay-only lock-in as Java's harness has it), on the unit elevation state of
[B1](2026-11-29-unit-elevation-state.md) and replacing the roof stand-in of [skid into a unit](2026-11-30-skid-into-unit.md).

## Question

Does an exact port of Java's skid into a building, its basement rules and a unit's stay inside reproduce Java's
moves — both units, every building hex and every die — on Java's own records?

## The rules ported (megamek `0f4d8ec25c`; `TWGameManager.java` unless named)

| Rule | Java | Sim |
|---|---|---|
| Skid into a building at a level below its top: next elevation `min(altitude, the hex's own BLDG_ELEV)` (no longer the building group's roof, worklist row 4) | `processSkid` :4233-4242, :4450-4456 | `_skid` |
| Unless a charge hit a unit in the hex (`bldgSuffered`): building takes `getDamageFor` = ceil(t/10 × (hexes − 1)) (CF only, `damageBuilding` :27913), unit `getDamageTakenBy` = ceil(t/10) on the side facing the hex (both halved with a wet CT); unit placed inside | :4672-4697 | `_skid_into_building` |
| CF left: skid ends; units at the skidder's level displaced (`processSkidDisplacement`, elevation-aware `stackingViolation`); basement roll; `checkBuildingCollapseWhileMoving`. CF 0: the hex collapses at once on its occupants, the skid goes on | :4709-4730, :4100-4139, Compute.java:552-680 | same, `_stacking_violation` |
| Basement roll 2d6 on first entry (2 two-deep feet, 3 one-deep feet, 4/10 one-deep, 11 one-deep head, 12 two-deep head, else none) | Building.java:315-346 | `_roll_basement`, `Board._bldg_basement` |
| `checkForCollapse`: floor loads; a ground-floor load above CF collapses the basement; the recheck loop runs it **twice**, falling every unit of the *basement map* — the units seen on the ground floor, accumulated over both passes (a unit left on the ground floor by an UNKNOWN basement is in it twice) | BuildingCollapseHandler.java:96-269 | `_check_for_collapse` |
| `collapseBasement`: each listed unit falls (`doEntityFall(…, Compute.d6(), …, intoBasement)`: direction die 1–6, 6 = no turn; elevation −depth, damage height = depth, kick table for "feet", punch for "head"; second pass: normal table, height 0); CF −round(t/10) × depth per fall; an UNKNOWN basement marks it collapsed, rolls the die and returns before the fall (no basement terrain) | :290-391, :24424-24818 | `_collapse_basement`, `_basement_fall` |
| `collapseBuilding`: rubble; damage ceil(phaseCF × (floors − floor)/10) in 5-point groups (punch table below the roof); a unit in the basement crushed; units above the ground fall; more than half the building's hexes gone → all collapse | :392-577 | `_collapse_building_hex`, `Board._bldg_group*` |
| Movement-phase end `applyBuildingDamage`: CF 0 hexes collapse; changed hexes take phase CF = CF and are checked for an overload collapse | TWPhaseEndManager.java:117; :27799-27870 | `_apply_building_damage` (in `_resolve_movement_end`) |
| Displacement into / out of a building: `calcElevation(src, dest)` with climb mode off (from the street: ground floor; a collapsed known basement: its floor), `passBuildingWall` (piloting + 0/1/2/5 by type, failed: ceil(CF/10) damage; the building −ceil(t/10)), collapse check, basement roll on the ground floor. **Rule tests only** for the wall roll: no Java replay covers a displacement into a building (a seeded wall-modifier error passes every replay) | :9234-9294, :27542-27629, Entity.java:2317-2480, 8773-8860 | `_displace`, `elevation.calc_elevation`, `_pass_building_wall` |
| Level-aware `stackingViolation` at execution (displacement, skid). **Rule tests only**: a seeded level-blind version passes every replay; `processSkidDisplacement` rechecks with the skidder's climb mode (on) after a displacement (review L4; 1 vs N only) | Compute.java:552-680; :4108, :4135 | `_stacking_violation`, `_skid_displacement` |
| A skid charge against a unit inside a building from outside it is impossible (the roll is still made) | ChargeAttackAction.java:253-260 | `melee.skid_charge_to_hit` |
| A unit keeps its elevation through a stay, turns, getting up (Java computes a step's elevation only on a hex step) and a fall in place (`doEntityFall` newElevation: inside keeps it, roof stays roof) | MoveStep.java:605-650; :24485-24511 | `_execute_move_steps`, `_seat_after_fall` |
| In-place fall heights inside: a failed roll in the move (`doEntityFallsInto`): \|elev\| − BLDG_ELEV, or the basement depth on the ground floor of a rolled hex (usually negative: no damage); end of phase (`doEntityFall(entity, roll)`): elev + depth(true) | :8962-8991, :24934-24958 | `in_place_fall_height` |
| Worklist row 16: a moving fall's start height is the hex's own roof, not the group's | MovePathHandler.java:338 | `moving_fall` (`hex_elevation`) |
| A unit in a basement is destroyed when absorbed fire brings the building down | BuildingCollapseHandler.java:476-483 | `firing.apply_damage` |

**Moves of a unit inside** (`movement.inside_moves`, also Princess's `_inside_paths`): until B3 the RL list offers the moves
that stay in the hex — the stay, getting up to each facing, turns in place (Princess: also staying down and turning
prone) — and the collapse filter (own mass on the start hex, ported 2026-11-29) decides what remains: where twice the
weight + 10 exceeds the CF, the stay alone (U1 (a)). The default search plans from the roof and is not used from inside.
**Princess's unit inside** goes through `princess_longrange.ranked_list` as before, which is Java's
`rankPaths` / `validatePaths` (PathRanker.java:100-276, read for this step): her stay prone has no step and stays
valid, so her validated unit list is not empty; when no path has expected damage she switches to `MoveToContact` and
ranks her long-range list, which the collapse filter empties (every long-range path starts with a step on her start
hex) and Java then ranks as it is (:271-273) — the sim does the same. Her long-range paths from inside are computed
from her elevation (B1) and are not Java-checked (B7). **So Princess's long-range move can leave the building**, and
the sim executes it without Java's exit rules (no `passBuildingWall` roll or CF loss, no per-step collapse check, a
`moving_fall` from the roof's height): such a move is flagged `unported` (addendum).

Not in B2 (scope B3+): moves out of a building, a skid across a roof checked for collapse (:4744-4750), fire with a
unit inside (B4), phase-end collapses after the firing phase (the sim still collapses at once there), a moving fall
into a building hex.

## Addendum: review fixes (2026-12-01, after `05c0c3a`)

Review verdict "merge after F1 and F2"; Java read at megamek main `0f4d8ec25c`.

- **F1, ported: physical attacks at a unit inside a building.** `PhysicalAttackAction.toHitIsImpossible`
  (PhysicalAttackAction.java:140-151): a target inside a building (`Compute.isInBuilding`) cannot be kicked or punched
  from outside it ("Target is inside building") or from inside another building ("… different building"); an attacker
  inside may attack a target outside. `melee.building_allows_physical` in `_adjacent_and_able`, so `can_kick`,
  `can_punch`, `physical_options` and Princess's choice (`select_best_physical`, which also feeds the
  expected-damage reward's `opp_melee_expected`) all apply it; the RL side has no melee. **Found reading the Java:**
  Java's Princess does not then stand idle — `PhysicalCalculator.getBestPhysicalAttack` scores her attacks against a
  `BuildingTarget` on the target's hex (PhysicalCalculator.java:420-424), which hits automatically
  (KickAttackAction.java:289-295) and damages the building (TWGameManager.java:12030-12045). Not ported (B4, with the
  phase-end building damage of B5); where it applies the sim makes no attack and the round log flags it
  (`physical_unported`, `melee.attacks_the_building_unported`), counted by outcome parity
  (`rolls["bldg_attack_opp_unported"]`) and the gate. Her path score's physical terms
  (`princess_physical`, `FireControl.guessToHitModifierPhysical`, FireControl.java:473-575) have no building check in
  Java and read the units' own elevations (`getElevation()`, :524-527): `physical_context` now reads the observation's
  `elevation` (Java's observation carries it; the sim's callers add it, `obs_with_elevation`, not in `to_obs_dict`,
  whose round-log snapshots the game hash folds), the hex's only as a fallback. The guess's woods count still draws
  the units at their hexes (line of sight to a unit inside: B4). Rule tests `TestPhysicalIntoBuilding` (outside →
  impossible; seeded control: the rule switched off / the hex without a building → possible; roof not inside; same
  building possible, other building not; attacker inside → possible; the physical phase flags it) and
  `TestPrincessPhysicalElevation`; `test_princess_physical.py` feeds Java's logged elevations.
- **F2, flagged (not ported): Princess walking out of a building.** Chosen: flag, not port — Java's exit path
  (`passBuildingWall` with its CF loss, the collapse check of every step, `lastElevation` inside) is B3's and not
  small. `Game._execute_move` marks a move that leaves a building from inside `unported` ("move out of a building
  (scope step B3)") in the move record; outcome parity counts `rolls["exit_<side>_unported"]`; the gate prints them
  per 1000 games with the B4 attacks (`exits_per_1000`). The RL list never leaves (only Princess's long-range list
  can). `TestExitFromABuilding`: from inside she either stays in her hex or the move is flagged (four cases; the far
  enemy walks her out, as in Java).
- **L1.** Rule table above: the displacement wall roll and the level-aware `_stacking_violation` are marked rule tests
  only. Proposed BACKLOG row: a Java collection that captures displacements into buildings.
- **L2, ported: level-aware stacking in the RL list and Princess's unit paths.** `_building_allows_stacking` assumed
  the unit in the hex stands on the roof and judged the step and the end alike from the mover's start hex. For a unit
  in a building hex (`movement.stacking_occupant`: its elevation and prone state, on the roof or inside),
  `movement.stacking_ok` ports both Java checks: a ground step into the hex is refused when its levels overlap the
  occupant's (`Compute.isEnemyIn`, MoveStep.java:3478-3485; every ground step of the sim's searches into a building
  lands on its roof — `stacking_step_ok`; not for a jump), and the end when `Compute.stackingViolation` finds an overlap
  (MoveStep.java:801: `calcElevation` from the start hex; a mek inside occupies one level). Passing over the hex is the
  step check alone: it goes into the pathfinders as `blocked_ok` (allowed: no blocked hex; refused: blocked outright,
  both forms; `_pathfind.c` unchanged); the end check is the output filters' (RL list, `princess_paths` candidates and
  end states, `RoundPaths` with the RL unit's occupant; a hypothetical enemy hex — the hex the RL unit left, the reply
  oracle's ghosts — keeps the roof rule). Effects: an enemy inside a building of height 2 — the hex is now in both
  lists (a mek climbs onto the roof two levels above it; stack.py at (3,3), CF 500); height 1 refused (the roof step
  overlaps); a jump onto a height-3 building with the enemy on its ground floor refused (`calcElevation` gives the
  ground floor); a walk over the roof above a prone enemy inside a taller building passes, cannot end there. **And a
  fix for units on a roof**: the roof rule let a mek step from a lower roof onto an occupied roof of a building topping
  level 2 (Java's `stackingViolation` reads the hex's level there and finds no overlap, but `isEnemyIn` refuses the
  step). Pinned: against the roof rule on every Downtown pair the level checks differ only in that class
  (`TestStackingLevels`). Java state corpus: 2 decisions move (`topup/downtown_locust_locust_s1_5` :14 / :18, Locust
  on a roof, the enemy on a taller roof two hexes away), toward Java: `M-roof` 153 → 55, `M-path` 10,205 → 10,195,
  lowered by hand; `TestStructureMass` on-roof Java-only 380 → 230, sim-only 329 → 334 (the +5: variants Java drops
  for `building_collapse` on the one path it keeps), its two counterfactual controls re-pinned with the cause.
  **Not threaded**: Princess's long-range search and decorations (`princess_longrange`) keep the roof rule (B7: not
  Java-exact on building boards).
- **L3.** `topup/downtown_locust_locust_s1_7:15` is an unconscious pilot (`M-pilot-out`: Java enumerates for the
  client's woken copy, RLBotClient.java:549-552), not B3 residue: `test_legal_lists` now counts 25 prone + 7 standing B3
  decisions and 1 `M-pilot-out`. B3's residue: **32 of 286** compared decisions (25 prone, 7 standing).
- **L4.** `_skid_displacement` rechecks with the skidder's climb mode on (TWGameManager.java:4135; the first check off,
  :4108) — 1 vs N only (`TestSkidDisplacementClimb` with a seeded climb-off control). The three dice-order
  differences (applyBuildingDamage's HashMap order, a whole-building collapse's hex order, Java's elevation comparator
  in collapseBasement / collapseBuilding) matter only when units in several hexes collapse at once: proposed BACKLOG
  row, not ported.
- **L5.** BACKLOG rows B4 and U2 say that a unit inside a building is now reachable state.

**Readings after the review fixes** (tree `0e3923d`; scratch `b2/fix/`):

- **Suites.** New rule tests (`TestPhysicalIntoBuilding`, `TestPrincessPhysicalElevation`, `TestStackingLevels`,
  `TestExitFromABuilding`, `TestSkidDisplacementClimb`, `test_parity_gate.py::…moves_out_of_a_building_counted`): all
  fail on `05c0c3a` (behaviour: the kick from outside allowed, the height-2 roof above an enemy inside refused, the
  exit unflagged, the recheck without climb mode; the others also for the new names). Unit suite at `-n 5`
  (compiled): **2,327 passed, 3 failed** — `test_passive_starts::…test_data_file_reproduces_the_tool` (known) and
  `test_game_hash.py::test_games_match_the_reference[compiled|python-jenner_downtown_sprint]`, **left red on
  purpose**: the references are re-recorded with the Downtown batch at integration (B8), not here.
- **Game hash** (`MEGAMEK_CHECK_ELEVATION=stale`, both references as committed, compiled and pure Python, identical
  lists in both forms): default **14 of 296** differ (05c0c3a: 12) — `locust_downtown` 1002, 1004, **1005**;
  `jenner_downtown` 1002; `preta_downtown` 1001, 1002, 1003, 1007; `treb_downtown` 1004; `hbk_downtown` 1000;
  `jenner_downtown_sprint` 1000, **1001**, 1002, 1004 (bold: new; `locust_downtown` 1002, `preta_downtown` 1002 / 1007,
  `treb_downtown` 1004, `hbk_downtown` 1000, `jenner_downtown_sprint` 1000 / 1004 have other digests than on 05c0c3a);
  long **6 of 64**, the same six (five other digests). **BattleForce 2 and every open-board cell IDENTICAL.**
- **Gate** (compiled, 25,000 games, 302 s, 5 workers): exit 1 with the **same 7 BRANCH + 1 MOVED groups as
  `05c0c3a`**, all Downtown. Game for game against 05c0c3a's records: 1,168 games differ (402 with another outcome),
  all Downtown; 844 of them carry the new `bldg_attack_opp_unported` flag (Princess next to the RL unit inside: the
  kick / punch on it is gone, F1; Java's attack on the building not ported), 27 an exit flag, the other 315 the
  stacking and physical-guess changes (L2, F1's elevations; 116 in the dual Locust cell). Changes of the group gaps
  against 05c0c3a's gate: `princess__preta_v_preta__citydowntown` WIN +4.2 → **+7.7\*** (now flagged), LOSS −8.3 →
  **−11.8\*** (flagged; away from Java) — the RL Preta inside a building is no longer kicked by Princess, who in Java
  attacks the building instead (B4: the flag fires 1.16 times per game in that group); `princess__jenner_v_jenner`
  (MOVED) WIN +0.8 → +3.0, LOSS −0.3 → −2.5 (vs the accepted gap: +7.3 / −6.8, toward Java); the others within 0.5
  point (`princess__locust` LOSS −5.5 → −5.8, DRAW +6.7 → +6.9, CAP +7.8 → +8.0; `dual__locust` CAP +8.9 → +8.8). The
  new per-1000 line (exits + building attacks): Princess Hunchback 208, Jenner 572, Locust 778, Preta 1,155, Trebuchet
  312 (100 games with an exit, 942 with a building attack).

## Validation (Java's dice, no JVM)

**New fixture** `tests/data/building_states.json.gz` (`tools/validation/building_states.py` from
`runs/java_corpus/4df46c5cb8/raw/{topup,skid}`: 157 Downtown games, megamek `4df46c5cb8`). The raw observations do not
store the action: a skid's move is identified by Java's own records (skid target numbers, the `skid_charge` hex on the
skid line, the fall's hit side, `delta_distance`); every candidate must agree on what the skid reads of the path.

- **64 skids into a building**: 56 identified and kept, 5 with several possible skid lines, 3 with another roll before
  the skid (counted). `TestSkidIntoBuilding` replays them through `Game._execute_move` on Java's dice in `seq` order
  (basement roll, the basement fall's d6 placed before its other dice, critical slots as Java's) and compares both units
  (hex, **elevation**, facing, prone, armor / structure, pilot hits, removal) and every building hex (CF, phase CF while
  the phase lasts, basement type, basement collapsed, rubble), no die left: **53 exact, 0 different** — 43 that stop on
  the ground floor, 6 double basement collapses, 4 where the hex reaches CF 0 and collapses at the end of the movement
  phase crushing the unit in its basement; 3 left out (an ammunition explosion inside a fall's critical hit — Java writes
  the critical record after the explosion's dice; weapon fire in the log; the round cap).
- **289 decisions of a unit inside**: `TestInsideDecisions::test_legal_lists` — 2 left out (a continued turn after a
  failed get-up: Java's path carries the MP already spent, the sim retries within one move); of the 287 compared, Java's
  list is the stay alone in 254 (209 ground floor, 45 basement) and the sim's is Java's in **all 254**; in 32 (25 prone,
  7 standing) Java offers more (walking or jumping out: B3) and the sim's list is a strict subset of in-place moves;
  in 1 the pilot is unconscious (`M-pilot-out`, Java lists the woken client copy's moves; reclassified on review, L3). `test_moves_replayed_on_javas_dice`: 238 stays and 5 get-up attempts made
  inside replayed exact (elevation kept, falls inside with Java's heights, end-of-phase rolls); left out: 20 moves out
  of the hex and 1 failed get-up on a jump path (B3), 23 with weapon fire in the log (B4), 2 continued turns.
- **Skid into a unit** (`tests/data/skid_unit_states.json.gz`, now with Java's building state per record from the stored
  collection): the 6 moves left out for a building (4 with the unit in the way inside, 2 going on into a building — one
  with the UNKNOWN-basement double fall, one CF 0 collapse followed by a second building) are **exact**: 173 compared,
  173 exact, 1 left out (the bridge-deck fall height, older).
- **Skid fixture** (`tests/data/skid_states.json.gz`, megamek before the building fields: no basement roll): its 8
  skids into a building are checked through their twins in the raw set (same game, state and dice): 6 replay exact
  there, 2 twins are among the ambiguous ones.
- **Seeded errors** (`TestSeededErrors`, each fails on ≥ 1 record): building charge damage +1; basement collapse run
  once; a basement roll of 4 read as none; no phase-end collapse; a stay re-seated on the roof (B1's seat); the
  roof-based search from inside; the collapse filter without the unit's own mass (U1 (b)).

Measured here: everything in this section.

## Game hash and gate

**Game hash** (`game_hash.py check`, both references as committed — recorded on sim `dba7421`, master's —, compiled and
pure-Python pathfinder, `MEGAMEK_CHECK_ELEVATION=stale`, tree `11c9f85`'s sim): default reference **12 of 296 games
differ, the same 12 in both forms**; long reference **6 of 64**, the same in both forms. Every one is a Downtown cell:
`locust_downtown` 1002, 1004; `jenner_downtown` 1002; `preta_downtown` 1001, 1002, 1003, 1007; `treb_downtown` 1004;
`hbk_downtown` 1000; `jenner_downtown_sprint` 1000, 1002, 1004; `hbk_downtown_long` 1001; `locust_downtown_long` 1000,
1001, 1002, 1004, 1005. **BattleForce 2 and every open-board cell IDENTICAL.** Attribution against the merge base
`e276679` (round logs played on both, scratch `b2/scripts/attr.py`): `jenner_downtown` 1002 and `jenner_downtown_sprint`
1002 are equal on base and branch (skid-into-unit's own differences); the other 16 first differ in a round with a skid
into a building (basement roll; 3 with a basement collapse). No reference re-recorded.

**Gate** (`outcome_parity.py gate --workers 4`, compiled, 61 cells, 25,000 sim games, 456 s; exit 1: 7 BRANCH, 1 MOVED,
all Downtown). Game for game against the skid-into-unit gate records (scratch `skidunit/gate/out`, sim `b28da46`):
21,809 identical, **3,191 differ** (1,829 with another outcome), all Downtown; 3,182 of them have a skid into a building
(base: stopped before it; branch: inside), the other 9 the base's flagged displacement into a building (the roof
stand-in; 31 base games carried an `unported` flag, 0 now). Per group (gap = sim − Java):

| Group | Verdict | Cause |
|---|---|---|
| `dual__hunchback_v_hunchback__citydowntown` | BRANCH B → A: DRAW −10.7 → −4.0, CAP −11.7 → −4.8 (toward Java) | the unit that skids into a building now lies inside, locked in by the collapse filter, as in Java — the "sim stalls less than Java" gap the scope named for B2 |
| `dual__preta_v_preta__citydowntown` | BRANCH B → A: DRAW −17.0 → 0.0, CAP −17.5 → −0.5, WIN +15.5 → +7.2 (toward Java); LOSS +1.5 → −7.2 (away, not flagged) | same |
| `dual__trebuchet_v_trebuchet__citydowntown` | BRANCH B → A: DRAW −13.2 → −5.3, CAP −15.2 → −5.8 (toward Java) | same |
| `princess__preta_v_preta__citydowntown` | BRANCH B → A: LOSS +8.7 → −8.3, DRAW −10.0 → +4.2, CAP −9.3 → +4.5 (toward Java; LOSS overshoots, not flagged) | same (the scope's "missing class": the scripted unit prone in a building ≥ 5 rounds) |
| `dual__jenner_v_jenner__citydowntown` | BRANCH A → B: DRAW −2.5 → **+10.3***, CAP −2.7 → **+10.2*** (away) | overshoot: the sim offers a unit inside only the moves that stay in its hex, Java lets a unit with jump MP jump out (bridge-fields entry: 65 of 74 locked hexes for the Jenner) — B3's jumps from inside |
| `dual__locust_v_locust__citydowntown` | BRANCH A → B: DRAW −3.2 → **+8.2***, CAP −2.5 → **+8.9***; WIN / LOSS −6.0 / −5.5 (away) | overshoot: the Locust is not locked in hardened / heavy buildings (2 × 20 + 10 ≤ CF) and Java lets it walk (and jump) out; the sim keeps it in (B3; 26 prone + 7 standing such decisions in the fixture, most of them Locust / Jenner) |
| `princess__locust_v_locust__citydowntown` | BRANCH B → B: DRAW −2.8 → **+6.7***, CAP −1.9 → **+7.8***, LOSS +4.9 → **−5.5*** (away) | same overshoot (B3) |
| `princess__jenner_v_jenner__citydowntown` | MOVED: WIN −4.3 → +0.8 (toward Java) | skids into buildings (both units) |

The three groups that move away from Java are the two units that are not locked in (Locust: light weight; Jenner: jump
jets) — the moves out of a building, scope step B3, which B2 deliberately leaves out (`movement.inside_moves`). Proposed
BACKLOG: none new; it is B3's row, now with this measurement.

## Suites

Unit suite at `-n 6` (tree `11c9f85`'s content, compiled pathfinder): **2,303 passed, 8 failed** before the corpus
re-pin; after it (same commit) the corpus tests pass, leaving 3 failures: the known
`test_passive_starts::TestMeasurement::test_data_file_reproduces_the_tool`, and
`test_game_hash.py::test_games_match_the_reference[compiled|python-jenner_downtown_sprint]` — that cell's seed 1000 is one
of the 12 Downtown games above (a skid into a building); expected until the references are re-recorded with the
Downtown batch (B8), which this step must not do. The merge base `e276679` had 2 failures (the passive-starts test and
`test_unit_elevation.py::TestNoUnseatedPosition` for skid-into-unit's `melee._At`, now listed as an exception).
Corpus (`java_corpus.py pin`): 10 of 2,367 states move (8 Downtown decisions inside, 2 BattleForce 2 under-bridge fire
states), 1 of 1,586 in the breach corpus, all from the reconstruction seating Java's elevation (worklist row 15);
`M-inside` 2405 → 2138, `M-under-bridge` 1244 → 1234, `F-plan-follows` 73 → 71, breach `M-under-bridge` 2 → 0, lowered by
hand with the cause. Validation suite (JVM) not run.

## Conclusion

A skid into a building, its basement and a unit lying inside are Java's on every compared Java record: 53 arrivals,
254 stay-only lists, 243 moves made inside, and the 6 skid-into-unit building cases. What stays short of Java is the
moves out of a building (B3: 32 of 287 compared decisions offer more in Java, addendum L3), fire at and from a unit inside (B4) and
the firing phase's collapses (B5).

## Next steps (proposed BACKLOG rows)

1. B3 now has its residue counted: 32 decisions (25 prone, 7 standing; addendum L3) and 21 moves out of the hex in the fixture,
   and its outcome cost: the Locust and Jenner Downtown groups overshoot Java's draw share by 7–10 points (gate).
2. A skid across a roof is not checked for collapse under its load (:4744-4750).
3. Phase-end `applyBuildingDamage` after the firing / physical phases (B5): the sim still collapses a hex the moment
   absorbed fire takes its CF to 0.
4. A moving fall into a building hex (Java: inside at the unit's elevation, `doEntityFall` newElevation; no such fall
   in the sim, which forbids the backward elevation-change step that causes it in Java).
5. Skid identification in raw records: 5 of 64 ambiguous; a collection that stores the action would close them.
6. Replay order of an ammunition explosion inside a fall's critical hit (Java writes the critical record after the
   explosion's dice): one arrival left out.
