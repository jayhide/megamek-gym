# Upstream MegaMek rules audit: net diffs base → head for what the sim reproduces (rules side)

> **Bottom line** — *Upstream rules audit: net diffs, Total Warfare, rules side* · kind `diagnostic` · verdict `measured`
> **Q:** Which upstream changes (486ca1a853 → 1ead294a6b) alter rules the sim reproduces, read from net code diffs under TW, Princess aside?
> **A:** 17 changes: 13 tracked (T-209..T-211, T-280), 4 new (T-300..T-303). Damage, crits, heat, skids, LOS, unit data, BV: no change. T-211 jump-water, T-282, T-283 corrected.

Date: 2026-12-15 · Status: concluded (read-only; nothing ported)
Git: megamek-gym `b2502c8`; megamek worktree branch `upstream-sync-1215` `6ed0f664b9`, diffs `486ca1a853..1ead294a6b`; mm-data `40a82b8e44` (main checkout) vs `43d5045934` (sync branch)

## Hypothesis

The survey ([2026-12-15](2026-12-15-upstream-megamek-survey.md)) triaged by commit subject and read about 160 of 1,653 commits. Its claim was that under Total Warfare upstream reproduces our base for to-hit, cluster table, AMS, PSR modifiers, falls, crits, heat, consciousness, skids, water MP, LOS and BV, apart from 14 listed changes. The sync ([2026-12-16](2026-12-16-upstream-sync.md)) ran the suites against the merged Java. Here the claim is checked from net code diffs, area by area. Changes hidden in refactors would show up as new rows. The main risk is the move of rule decisions behind `Game.getRulesManager()` (`common/rules/**`, `TWRulesManager` / `CoreRulesManager`).

## Setup

- **Method.** Per area, `git diff 486ca1a853 1ead294a6b -- <path>` on the Java that the sim mirrors. Method bodies were extracted at both revisions and diffed side by side. Every `TWRules*` override that a moved decision now calls was compared with the base code it replaced. `git log -S` / `--follow` was used to find commits.
- **Scope.** 1v1 / 1vN biped meks, Total Warfare pinned. Harness options: forced withdrawal off, fire off, sprint optional. The six units, their ten weapon / ammo types, AMS, CASE, C3i and the small cockpit. The five boards.
- **Out of scope.** Princess (the other audit, [2026-12-16-upstream-princess-audit.md](2026-12-16-upstream-princess-audit.md)), Core-only branches, and options left at their defaults.
- **Who read what.** Five read-only passes: movement / PSR (two passes), damage / crits / pilot, to-hit / LOS / heat, and physical / turn structure / unit data / boards / BV. Three claims were re-read directly:
  - the jump-water commit `4407c2de2e`;
  - the initiative loop at base (`TWGameManager.java:2401-2440` at `486ca1a853`) and `de6785ff1d`;
  - `MoveStep.isInPlaceAction` (head 3111-3117), with the bridge's `RLBotClient.enumerateLegalMoves`.
- **Tags.** `[read]` means both sides of the Java were read; `[inferred]` means not checked line by line. Line numbers are at `1ead294a6b`, paths under `megamek/src/megamek/`.

Effect class: **die** changes which dice are drawn or their order; **modifier** changes a target number or damage value; **legal move** changes the legal-move set or MP; **rare** means the change only fires in rare states.

## Results

### 1. Movement and piloting rolls

| # | Change (for our scope) | Java at head (commit) | Sim today | Effect | Tracked | Validation that would see it |
|---|---|---|---|---|---|---|
| M1 | [read] Jump landing in water: the PSR gets a flat **0** at every depth ("jumping into depth N water", plus `adjustDifficultTerrainPSRModifier`). Base used the walking table: −1 at depth 1, 0 at depth 2, +1 at depth 3+. Depth 1 becomes one harder, depth 2 is unchanged, depth 3+ one easier, and a roll is made at every depth, before and after. Walking entry keeps −1 / 0 / +1 (`TWRulesPSR.getWaterLevelModifier`). The same method feeds the path success odds (`SharedUtility` 641), so the 0.3 filter and Princess's fall term move with it. | `common/units/Entity.java` `checkWaterMove` (`4407c2de2e`); `MovePathHandler.java` 1656; `client/ui/SharedUtility.java` 641 | `movement.water_psr_modifier` (≤1 → −1, 2 → 0, else +1) is used by both jumps and walks. Jump uses: `game_movement._resolve_jump_water_psr`, the jump enumeration in `movement.py` and `_pathfind.c`, `princess_paths` (bridge climb-off jumps), `princess_longrange` (jump decorations) | modifier, legal move (Jenner, UrbanMech: BattleForce 2 depth 1, Downtown) | T-211, corrected | `test_jump_landing_psr.py` (parameters (1,4,4), (2,5,6), (3,6,8) encode the old rule); `test_breach_replay.py::TestMoveReplay` (stored Java data); `test_pathfind_moves.py` / `test_pathfind_ext.py` once both forms change |
| M2 | [read] **Getting up while immobile becomes legal and costs a fall.** `compileIllegal` skips `isMovementPossible` for GET_UP, CAREFUL_STAND, GO_PRONE and HULL_DOWN (`isInPlaceAction`). Base refused every step of an immobile unit there (`isImmobile() && !isBracing()`). A prone mek with an unconscious pilot (or a shut-down mek with the MP) now compiles a legal GET_UP. The bridge builds every path from a GET_UP base (`RLBotClient.computePaths`), so it lists this one. `MovePathHandler` has no immobile refusal at base or head, so it plays the step: +1 heat, prone cleared, `doSkillCheckInPlace` draws **2d6** against IMPOSSIBLE, the roll fails, and `doEntityFall` follows (fall damage, the facing d6, a pilot hit). The unit can get the same GET_UP again in a continued turn (`continueTurnFromFall`). | `common/moves/MoveStep.java` 3111-3117; `server/totalWarfare/MovePathHandler.java` 3123-3150; `TWGameManager.java` `doSkillCheckInPlace` 9204-9255 | `movement.enumerate_moves` (~968): shut down or unconscious → `_stand_still_moves` only (cites the base rule) | legal move, die, rare (prone and unconscious) | **NEW → T-300**; corrects T-283 | `test_val_pilot.py` (unconscious fixtures), `test_val_get_up.py`, `test_val_leg_loss.py` getting-up test (the T-283 evidence). None plays the move: needs a prone mek with an unconscious pilot whose GET_UP is chosen |
| M3 | [read] Basement roll 9 becomes `ONE_DEEP_NORMAL_INFANTRY_ONLY` (depth 1); dice unchanged. Mek elevation, LOS and MP are unaffected (`Hex.floor()` leaves basements out). It leaks through `Hex.depth(true)` into: the in-place fall height (a mek at elevation 0 inside such a hex falls height 1, not 0, which doubles fall damage); `doEntityFallsInto`; `Entity.calcElevation`; `isElevationValid`; and `BuildingCollapseHandler.collapseBasement` (a no-op, but it sets `recheckLoop`). | `Building` basement type for roll (`814b2e357f`); `TWGameManager.java` `doEntityFall` ~25197, `doEntityFallsInto` ~9603; `Entity.java` 2923-2952 | `game_movement._roll_basement` maps 9 → NONE. `board.BASEMENT_DEPTH` already gives the infantry-only type depth 1, and `basement_depth` plumbing (`game_psr`, `elevation`, `inside`, `los`) mirrors `depth(true)`: the one table entry carries the leaks | rare (Downtown, mek inside a building) | T-211, sharpened | `test_buildings_inside.py` (basement roll, in-building fall), `test_skid_unit.py`, `test_val_bridge_fields.py` |
| M4 | [read] Unconscious pilot's roll to avoid fall damage: built as AUTOMATIC_FAIL, resolved without dice like IMPOSSIBLE (one hit). Base built it from `getBasePilotingRoll`, already IMPOSSIBLE when unconscious: same dice and outcome; only the recorded target differs (2147483646 vs 2147483647). | `TWGameManager.java` `checkPilotAvoidFallDamage` 25061-25120 | `crew.py` fall pilot-damage roll | label only | T-281 (no behaviour change) | `test_val_pilot.py` `[legged_prone_trace]` (record value) |
| M5 | [read] Domino effect (a displaced unit enters an occupied hex): the occupant's step-out roll uses the occupant's own base piloting roll (base: the passed roll or the mover's), and a prone or immobile occupant gets no roll. | `TWGameManager.java` `doEntityDisplacement` ~9893-9905; `TWRulesMovement.java` 180-200 | not ported (`game_movement` records `"unported": "domino"`) | modifier, rare | **NEW → T-302** (with T-031) | none: a skid into a unit that is itself pushed on |
| M6 | [read] Accidental fall from above: same to-hit and damage; displacement through `getAccidentalFallDisplacement` (same offsets and order); a faller pushed off the board is removed from play; damage type `DAMAGE_PHYSICAL_NONATTACK` (no mek effect under TW). | `common/compute/Compute.java` `getAccidentalFallDisplacement`; `TWGameManager.java` accidental fall | not in the sim | rare | **NEW → T-303** | none: a fall onto an occupied lower hex at a board edge |

Not an upstream change: **T-282**. `TWRulesPSR.legDamageModifiers` (104-131) is the base `BipedMek.addEntityBonuses` (base 309-346) with TacOps leg damage off: destroyed leg +5, skipping its actuators; hip +2, then continue; each upper leg / lower leg / foot actuator +1. `RulesPSR.hitActuator` matches the base `TWGameManager` 20330-20385. The old Java gave the same 12, so this is a sim or fixture gap.

**No change** (base and head compared):
- **MoveStep:**
  - water MP (standing meks; the BattleForce 2 bridge `bridge_elev 0` is still in the water column);
  - the run-into-water prohibition (covers sprint);
  - backward elevation change, `maxDown`, cliffs (`tacops_climbing` off);
  - jump compile (the `Math.clamp` is infantry-only);
  - `crossesBridgeDeckOffExit` (prohibited locations only);
  - pavement and road;
  - sprint legality (`canUseSprint`, the MP bands; only the 0-MP-infantry guard `039a4d02ac` changed).
- **MovePath:** the bad-leg danger block is Core-only; FLEE / DEPLOY and infantry branches are not ours.
- **Pathfinders:** LongestPathFinder, AbstractPathFinder and MovePathFinder have tags and imports only. CachedEntityState is a switch refactor. NextStepsAdjacencyMap and MovePathDestinationMap add mechanical-booster branches only. ShortestPathFinder has no diff.
- **`SharedUtility.doPSRCheck`:** the running-with-damage and landing-with-damage checks now return lists, and TW yields the same single roll.
- **MovePathHandler:**
  - per-step PSR order: building → skid → sideslip → rubble → reckless → bog-down → water → backward;
  - get-up processing; `TWRulesHeat.standingHeat()` = 1;
  - `setLocationsExposure` moved into MPH: same call sites (per step, at move end), and its extra branch needs `treatBreachedLegAsDestroyed()`, which is false;
  - end-of-move `delta_distance` / `mpUsed` accounting (the TMM inputs);
  - building entry and exit, `passBuildingWall`, `checkBuildingCollapseWhileMoving`;
  - jump landing (`checkLandingWithDamage` gives one roll under TW; collapse on landing).
- **Skid:** `Entity.checkSkid` gains only a `skidEnabled()` gate (TW: true). Mek `processSkid` has the same TN, distance, damage `skidDistance × ceil(round(w/10)/2)` in 5-point clusters, bridge catch and level drops; the new branches are vehicles only.
- **Buildings and bridges:**
  - `BuildingCollapseHandler.checkForCollapse`: floor loads, CF test, collapse damage and fall PSR are unchanged; the `topFloorCollapse` removal is WiGE only, and `collapseAll` was unused in base;
  - bridge collapse under weight is unchanged;
  - `Building.getDamageReductionFromOutside` (HEAVY / HARDENED values) affects infantry only;
  - `Compute.isInBuilding` is the same for meks.
- **Compute:**
  - `isPilotingSkillNeeded`: the new gates `isMoveIntoWaterDangerous()` and `skidEnabled()` are true under TW;
  - `isValidDisplacement`: `getMaxDisplacementElevationChange()` = 2 = TW `getMaxElevationChange()`;
  - `getValidDisplacement`: only a range helper was extracted.
- **Entity and Mek MP:** `getWalkMP` / `getRunMP` / `getSprintMP`, heat MP reduction, `isImmobile`, `getBasePilotingRoll`, terrain PSR modifiers, `getMaxElevationChange` (2), `getJumpMP` (torso jets only in depth 1), and run MP through `TWRulesMovement.getMekRunMP`.
- **TWGameManager:**
  - `resolvePilotingRolls` and `checkForPSRFromDamage` (hull-down gates only);
  - falls: `reduceFallDamageIntoWater`, `facingChangeAfterFall`, `getFacingForFall` (d6 − 1), the damage formula.
- **Rubble:** `checkRubbleMove` adds only the "ultra-rubble" +1 (level > 5; collapse rubble is ≤ 4).
- **RulesUnderwater:** breach target 10, `breachOnLowRoll` false, underwater MP cost 3, underwater ranges unchanged.

### 2. To-hit, line of sight, cover

| # | Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|---|
| F1 | [read] A standing mek in depth-1 water (`PartialCover.isInPartialWater`) gets **+1 "partial cover (water)"**, but only when the line itself gave no cover, so the total stays +1. It applies even when the attacker is higher. The exception is unchanged: an attacker with a submerged weapon takes the table and no +1. | `common/actions/compute/ComputeTerrainMods.java` 256-260, 293-295; `common/PartialCover.java` 83-93 (`25f287ed4c`, `e072bf2d07`, `522d921573`) | `firing.compute_to_hit` adds +1 for `line_cover` only; `firing.water_partial_cover` sets the table only (its docstring cites the old Java) | modifier (frequent on BattleForce 2) | T-210 (confirmed) | `test_val_water_cover.py` (the 6 failures on the new Java); `test_water_cover.py` (sim-only expectation to flip) |
| F2 | [read] Short-building cover needs the target's top at roof level: `PartialCover.canReceive && relHeight() == BLDG_ELEV` (was `relHeight() == 1`). (a) A standing mek on the ground floor of a building 2+ levels high loses the cover: the +1, the partial-cover table and the leg hit on the building. (b) **New:** a standing mek one floor below the roof (elevation `bldg_elev − 1 > 0`) now gets cover it never had. Roofs and basements: no cover, before or now. | `common/actions/WeaponAttackAction.java` 796-817 (`f94f08f2a0`, `2f99eb24bd`) | `firing.short_building_cover` (not prone, CF > 0, elevation 0: the old predicate), which also feeds `target_has_partial_cover`, `cover_building_hex`, `inside_hit_table` | modifier, rare (meks inside Downtown buildings) | T-210, corrected (adds (b)) | `test_buildings_fire.py::TestFireDuels` (`inside_standing`, `inside_short`; stored `building_fire_states`) once re-collected; (b) needs a case: a standing mek at elevation `bldg_elev − 1` |
| F3 | [read] Short-building cover no longer stacks with line cover. Its +1 is appended only if `partialCoverModifier` rose, which under TW defaults means +1, not +2, when the line already covers. The table and the damageable-cover building are unchanged. | `common/actions/compute/ComputeToHit.java` 694-709; `LosEffects.java` 1176-1186 (`58c29847c1`) | `firing.compute_to_hit` adds the two +1 independently | modifier, rare | T-210 (confirmed) | `test_buildings_fire.py::TestFireDuels` re-collected; check that it holds a ground-floor target with line cover |
| F4 | [read] Above / below hit tables inside one building compare `attacker.getElevation()` (was `getWeaponFiringHeight()`: 1 standing, 0 prone). Same floor, both standing: the normal table (2d6), where it used to be above (1d6). Floor 0 to floor 1: below (was normal). **The number of dice changes with the table.** | `ComputeToHit.java` 480, 2102-2107; `ComputeTerrainMods.java` 379-393 (`c142bf6abb`) | `firing.inside_hit_table`: `a_elev = 0 if prone else 1` | die, rare (same-building fights on Downtown) | T-210, corrected (die effect) | `test_buildings_fire.py::TestFireDuels` `same_building_*`: `test_the_duels_cover_the_rules` asserts `tables["4"] >= 4` above hits and will fail once re-collected; `test_java_corpus.py` M-inside slice |

**No change:**
- **LosEffects:**
  - water blocking: TW `waterBlocksLOS()` = true; `crossesWaterSurface` equals the base expression for non-hovers;
  - woods count `(light+lightSmoke) + 2(heavy+heavySmoke) ≥ 3`, which equals base without smoke;
  - partial cover `partialCoverModifier()` = 1;
  - divided lines: `useLeftPath` = `dividedLeftBetter`;
  - `calculateLOS` and its best-of wrapper;
  - attack height `getHeight()`, which equals the old firing height for meks.
- **ComputeToHit:**
  - gunnery base;
  - range brackets and minimum range (`Compute.getRangeMods`; C3 moved to `TWRulesC3`, the same branch);
  - attacker movement;
  - target movement (`getEarnedTargetMovementModifier`; the gamemaster delta is 0);
  - prone (`proneFireWithOneArm` = option);
  - arm actuators;
  - secondary target;
  - target terrain;
  - immobile −4 (`TWRulesTarget.addImmobileMod`);
  - large target (superheavy only);
  - sensors;
  - heat `getHeatFiringModifier` (+1/8, +2/13, +3/17, +4/24);
  - the new `toHitIsImpossible` gates do not fire for us;
  - arcs: `TurretFacing.weaponFacing` is identical for mek weapons, and twist eligibility only adds charge / DFA;
  - `ComputeSideTable` and `ToHitData` have no diff.
- **Core-only:** the survey's "water no longer blocks LOS" is confirmed Core-only, and even there the shot stays impossible (`shotBlockedByWater`).

### 3. Weapon resolution, damage, criticals, pilot damage

No change in our scope. Compared method by method:
- **Weapon handlers.** WeaponHandler partial-cover block extracted (same predicates and order); `applyHeatOnStrike` is null for our weapons; building damage scale stays 1.0 except fortress and emplacement; direct blow is off; `getReachableAimedLocation` changes only for leg / swarm attacks; `checkInsulator` draws no die without an insulator. The PPC handler still uses `getDamage(nRange)` for the Snub-Nose; capacitor and field inhibitor are off. The AC, SRM and MG handlers change only infantry arguments. In MissileWeaponHandler the AMS options go through `TWRulesEquipment` (same values, `getAMSMultiShot` false).
- **Cluster table and AMS.** `Compute.clusterHitsTable` / `missilesHit` are identical; the new `missiles ≤ 0` guard is unreachable. `assignAMS` runs the same checks in the same order.
- **Weapon and ammo stats.** Weapon classes and ammo for all ten types: damage, heat, ranges, minimum range and shots unchanged (flags and metadata only).
- **Hit tables.** `Mek.innerRollHitLocation` tables unchanged (PLAYTEST_1 removed). The aimed-shot 2d6 moved to `TWRulesTarget.checkAimedLocation`, same test. The punch table moved to `TWRulesCharts.getPunchHitLocation`, same entries. TAC: `EFFECT_TAC` still gives one crit (`blockTAC` false).
- **TWDamageManager.**
  - `damageMek` armor → structure → transfer is the same for standard armor;
  - `clearCriticalChecks` scales only the location crit modifier, which is 0 for us;
  - CASE and explosion reduction: `TWRulesExplosions.explosionDamageReduction` is the base code verbatim, and `explosionsAreReduced` is false;
  - `getTransferLocation` drops `specCrit`, which only AP / tandem ammo sets;
  - head-hit pilot damage is unchanged; the tainted-atmosphere hook needs a tainted atmosphere;
  - the searchlight roll (T-217) is newly gated on `damage > 0`, which always holds there.
- **Criticals.**
  - `criticalEntity`: crit roll table, slot selection and limb blow-off identical;
  - `applyEquipmentCritical`: the AC first-crit ignore is Core / playtest only;
  - leg-actuator PSRs through `RulesPSR.hitActuator`: +1 upper / lower / foot, +2 hip, as base;
  - gyro +3;
  - `explodeEquipment`: 2 pilot hits (`TWRulesPilot.getExplosionPilotHits`).
- **Pilot damage.**
  - `resolveCrewDamage` → `RulesPilot.pilotHits`: same loop, one 2d6 per new hit, stops at the first failure;
  - `escalatingFailure` gives 3/5/7/10/11, as `getConsciousnessNumber` did (6+ hits now returns 11, but such a crew is dead and does not roll);
  - **TW does not defer consciousness rolls**: pending rolls are set only by `CoreRulesPilot`, so the new phase-end `resolveCrewConsciousness` calls draw nothing under TW;
  - the wake-up roll is the same.
- **Hull breach.** `breachCheck` (target 10, one 2d6), `breachLocation` (`treatBreachedLegAsDestroyed` false) and `doSetLocationsExposure` (the new BREACHED guard repeats the one in `Entity.setLocationStatus`) are unchanged.
- **Destroying units.** `destroyLocation` / `destroyEntity` are unchanged; ejection changes only Edge and flag timing.

### 4. Heat

No change in our scope:
- **Generation.** `addMovementHeat` moved to `HeatResolver` 75-113 with the same branches; jump heat is `Mek.getJumpHeat(d)`; standing heat is 1; weapon heat is `getHeatByBay()`; engine-crit heat is unchanged.
- **Dissipation.** `getHeatCapacity` / `getHeatCapacityWithWater`: heat sinks gained On / Off modes, default On, switched only by player packets, which Princess and the bridge never send.
- **Shutdown.** The avoid target `4 + 2·((heat − 14)/4)`; its TacOps −5 is now gated by `tacops_avoiding_shutdown` (default false). The restart target is unchanged.
- **Life support.** 15 → 1, 25 → 2.
- **Heat cook-off bin choice.** `TWRulesHeat.explodeAmmo`: same filters and order (largest rack, then most damage, first wins; T-240 unchanged).
- **Dice.** No dice were added, moved or removed in the mek heat branch.

### 5. Physical attacks

| # | Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|---|
| P1 | [read] Kick to-hit: +2 upper leg, +2 lower leg and +1 foot now count for **both** legs (loop over `getLegLocs`) and stack across legs. Base counted the kicking leg only. | `common/actions/KickAttackAction.java` 381-392 (`a395eb2a06`, `22093320a1`) | `melee.compute_kick_tn` (kicking leg only) | modifier | T-209 (confirmed) | `test_val_physical_exchange.py`: no fixture has a damaged non-kicking leg; needs one |
| P2 | [read] Kick damage halves per destroyed upper / lower actuator in **each** leg, and is 0 if either hip is gone (unreachable: legality needs both hips). Flooring at each step equals the old single floor. | KickAttackAction.java 138, 167-178 (`a395eb2a06`, `cfe58c88fd`) | `melee.kick_damage` | modifier | T-209 (confirmed) | as P1 |
| P3 | [read] Wet kick (depth-1 water or deeper) halves rounding **down** (base `ceil`). Only odd values move: Jenner 7 → 3 (was 4), Preta 9 → 4 (was 5), a 5 after one halving → 2 (was 3). | KickAttackAction.java 181-184 (`1c3f5e40b3`) | `melee.kick_damage` (`math.ceil`) | modifier | T-209 (confirmed) | none: a Jenner or Preta kicking from depth-1 water on BattleForce 2 |
| P4 | [read] Kick damage minimum 1 after all halvings. | KickAttackAction.java 188 | `melee.kick_damage` (no floor) | modifier, rare | T-209 (confirmed) | none: a Locust or UrbanMech with 3+ halvings |
| P5 | [read] Wet punch (depth 2+, standing) halves rounding down (base `ceil`). | `common/actions/PunchAttackAction.java` 436-438 (`22093320a1`) | `melee.punch_damage` | modifier, rare | T-209 (confirmed) | none: a punch from depth-2 water |
| P6 | [read] Punch damage minimum 1 (e.g. UrbanMech 3 halved twice: 0 → 1). | PunchAttackAction.java 446 | `melee.punch_damage` | modifier, rare | T-209 (confirmed) | none: a punch from a damaged arm that computes to 0 |

**No change:**
- **Resolution.** `resolveKickAttack` / `resolvePunchAttack` (renames only); the retractable-blade break roll moved to `TWRulesPhysical`, the same `d6(2) > 9`.
- **Order and dice.** `resolvePhysicalAttacks` order unchanged; `preTreatPhysicalAttack` keeps its dice order.
- **Values.** `getKickPushPSR` unchanged. The `TWRulesPhysical` values equal base: kick −2, punch 0, and charge damage, which equals `melee.charge_damage`.
- **Tables and to-hit.** Punch and kick tables unchanged; `setCommonModifiers` (large target gated off under TW, spotting, climbing option off); punch to-hit; kick legality.
- **Charge / DFA.** Princess still cannot choose them: no charge / DFA in `client/bot/princess` at either revision.

### 6. Turn structure, game end, damage levels

| # | Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|---|
| T1 | [read] Initiative: base ran the whole teams roll (every team's 2d6 plus tie re-rolls) **once per team** inside the team loop, so a 1v1 round rolled twice and the second pass decided. Head rolls once. | `server/totalWarfare/TWGameManager.java` 2963-3002 (`de6785ff1d`) | `game._roll_initiative` draws one pair per round (plus re-rolls on ties): **already head's count** | die (Java's seeded stream) | T-280 (confirmed; no sim change follows) | seeded fixtures (T-280); `sim_validation/test_roll_log.py` initiative trace; `test_continued_turn.py` |
| T2 | [read] `Mek.isCrippled`: "engine and gyro hit" is now `engineHits ≥ 1 && gyroHits ≥ 1` (base `== 1 && == 1`). Engine 1 + gyro 2 is now CRIPPLED instead of HEAVY, which moves Princess's morale target (`MoraleUtil`, through `getDamageLevel`) by one and can skip her 2d6 when the target reaches 12+. It also flips the observation's `crippled` field. Forced withdrawal stays off. | `common/units/Mek.java` 6951 (`46e001cb9d`; the subject names bombs and gyro, so a subject triage misses it) | `unit.Unit.is_crippled` (`== 1 and == 1`); `princess_morale.damage_level` | modifier, die, rare | **NEW → T-301** | none: an injected engine 1 + gyro 2 state (`test_val_ammo.py` crippled tests' pattern) |

**No change:**
- **Initiative.** `TurnOrdered.rollInitAndResolveTies`: the new guards do not fire, streak compensation is off, and `TWRulesGame.getInitiativeOrder` is verbatim, so 1vN turn interleaving is unchanged.
- **Turn order and phases.** `determineTurnOrder` is unchanged. In `TWPhaseEndManager` the extra `resolveCrewConsciousness` calls draw nothing under TW, and the other additions are gated off.
- **End phase.** Same order.
- **Victory.** `BattlefieldControlVictory` gives the same result; objectives and victory points are off.
- **Board set-up.** Board instantiation through `TWBoardTransformer` takes the same steps.
- **Damage levels.** `isDmgHeavy` / `Moderate` / `Light` gained a `checkCrew` argument that is passed as true, which equals base.

### 7. Unit data, boards, Battle Value

No change in our scope:
- **Unit files.** The six MTF files (mm-data `40a82b8e44` → `43d5045934`) keep their armor, structure, engine, heat sinks, gyro, cockpit, jump MP and every critical slot. The survey listed fluff, metadata, key casing and the engine string. Also changed, all handled by `MtfFile` at head:
  - the `Weapons:` block order (Trebuchet, Locust), which the parser skips;
  - quirk order;
  - `(OMNIPOD)` casing (matched upper-case);
  - `heat sinks:11 IS Double`, `structure:IS Standard`, `Biped OmniMek`.
- **Equipment names.** Every critical-slot equipment name resolves at head with the same count.
- **Boards.** The five boards differ in the copyright line only.
- **BV.** `MekBVCalculator`, `HeatTrackingBVCalculator` and `BVCalculator`: only flag tests on explosive items, the VRRP cockpit, the torso-cockpit term and the TAG / C3 order changed, none of which touches our units. Not read: the helpers outside these three files. After the cut-over the per-unit `bv` cross-check (`test_val_unit_state.py`) will show any drift.

### 8. Counts

| | Count |
|---|---|
| Changes found (rows above) | 17 behaviour changes (18 rows: M1-M6, F1-F4, P1-P6, T1-T2; M4 is a record label only) |
| Already tracked | 13: T-209 ×6, T-210 ×4, T-211 ×2, T-280 ×1; plus M4 under T-281 (record label only, not counted) |
| New | 4: T-300 (immobile get-up), T-301 (crippled), T-302 (domino roll), T-303 (fall from above) |
| Areas with no change | 7: weapon resolution / cluster / AMS; damage / crits / breach / pilot; heat; LOS and the rest of to-hit; skids / buildings / bridges / rubble / sprint; physical resolution and turn structure apart from the rows; unit data / boards / BV |

## Conclusion

Read from net diffs, the survey's main claim holds: under Total Warfare the moved rule code (`TWRules*`) reproduces the base for damage, criticals, consciousness (dice order included), hull breach, heat, LOS, skids, buildings, bridges, sprint, unit data and BV. The real changes in sim scope fall into three groups:

- **Melee:** five rows (T-209).
- **Cover:** four rows (T-210).
- **Jump-water and basement:** two rows (T-211).

Four new changes are all rare: the immobile get-up, the crippled definition, the domino roll and the fall from above.

Corrections to the earlier entries and lines:

- **T-211, jump into water.** The new rule is depth-dependent against the sim: depth 1 one harder, depth 2 the same, depth 3+ one easier. The port needs a jump-only modifier, because walking keeps the table. Depth 2 is why `test_val_water_jump` cannot see the change.
- **T-211, basement 9.** It carries a fall-height leak (in-place fall height 1).
- **T-210.**
  - The short-building predicate also grants cover one floor below the roof.
  - The inside hit-table change alters dice as well.
  - "No live case fails" holds only because the Downtown fixtures are stored, not live.
- **T-280.** The old Java rolled initiative twice per 1v1 round, and the sim already draws head's count.
- **T-281.** The record label changes; behaviour does not.
- **T-282.** Not upstream: the old Java gave the same 12, so it is a sim or fixture gap.
- **T-283.** Not a state the old seeds never reached, but an upstream legal-move change (T-300): the immobile get-up is now listed and played with a 2d6 and a fall.
- **Survey.** It missed `46e001cb9d` (T-301) and the extra unit-file differences, none of which alters loading.

Two refactor risks were seen and are already covered by the sync's TW pin, which is verified at each game start:
- `TWDamageManager.setGame` and `TWPhaseEndManager` fall back to `CoreRulesManager` when the `rules_system` option is null;
- `Game.rulesManager` is static.

**The five largest for training fidelity:**
1. Water +1 cover (F1): every shot at a mek standing in depth-1 water on BattleForce 2.
2. Kick actuators counting both legs (P1 + P2): every kick after a leg crit, and Princess's kick choice.
3. Jump-into-depth-1 water one harder (M1): Jenner and UrbanMech jumps on BattleForce 2, the odds filter and Princess's decorations.
4. Wet kick rounding down (P3): Jenner and Preta kicks from depth-1 water.
5. Inside-building hit tables and short-building cover (F2-F4): rare, but they change the table, the dice and up to +1 per shot inside Downtown buildings.

**Not covered** (read neither here nor in the survey). The first eight items of the original list are read in the addendum below; still open:
- Whether the fork's RollLog hooks still fire in moved code (`RulesPilot.pilotHits`, `TWRulesTarget.checkAimedLocation`, `assignAMS`). The sync re-seated them, and an independent merge review checked them; `sim_validation/test_roll_log.py` on re-collected traces is the check.
- Within the addendum's scope, read only as far as their gates: the bodies of `Compute.isNonAerospaceOverflight` and of the report dispatcher `sendNewSpecialReportsTo`, whose results reach only unreachable branches; `Mek.getMtf`; the FrankenMek and fortify additions.

## Next steps

1. At T-208's cut-over, re-collect with cases that exercise the rows, then port as one sim batch with T-212..T-214 and T-330..: T-209, T-210, T-211 (jump-only modifier), T-300, T-301; T-302 and T-303 only with T-031.
2. Cases to add (none exists today):
   - a damaged non-kicking leg;
   - a Jenner or Preta kick from depth-1 water;
   - a standing mek one floor below a roof, and a ground-floor target with line cover;
   - a prone unconscious mek whose GET_UP is chosen;
   - an injected engine 1 + gyro 2 state;
   - a Jenner jump into depth-1 water whose landing fails.
3. Re-file T-282 as a sim or fixture gap. When the T-280..T-283 lines are next touched, apply the corrections above.
4. After the port, re-record the Java citations in the sim docstrings that moved: `crew.consciousness_number` → `RulesCharts.escalatingFailure`; CASE II → `TWRulesExplosions`; actuator PSR → `RulesPSR.hitActuator`; `firing.water_partial_cover` / `inside_hit_table`; `TWGameManager` line numbers about +400 to +700.

## Addendum: MovePathHandler, Entity / Mek / Compute, deployment, boards, BV

Date: 2026-12-15 · Status: concluded (read-only). Scope: the eight "Not covered" items of the main pass. Same method, tags and columns. Two read-only passes: MovePathHandler (all 130 hunks); Entity, Mek, BipedMek, MekWithArms and Compute (method bodies extracted at both revisions and compared with comments and whitespace removed). Items 3 to 8 were read directly. The `canGoDown` refinement and the shut-down get-up below were re-read directly.

**Result: no new change.** One tracked row (T-300) widens, and one port detail is added to T-211. The counts in section 8 stand.

| # | Change (for our scope) | Java at head (commit) | Sim today | Effect | Tracked | Validation that would see it |
|---|---|---|---|---|---|---|
| A1 | [read] The immobile get-up (M2) also reaches a **shut-down, conscious** mek. Nothing in `getWalkMP` checks for shutdown: walk is base − heat/5 (`BipedMek.getWalkMP` 170-188). A mek stays shut down only at heat ≥ 14, since the restart is automatic below 14. So every unit but the UrbanMech keeps the 2 MP for GET_UP at heat 14-19: Trebuchet 3, Preta 4, Hunchback 2, Locust 6, Jenner 5. The Hunchback loses it at heat 20 and the Trebuchet at 25. A mek falls when it shuts down (base roll `AUTOMATIC_FAIL`, `isShutDownThisPhase`), so the state is prone and shut down, which is the case of every heat shutdown that is not restarted. The GET_UP rolls 2d6 against `AUTOMATIC_FAIL` (`Entity.getBasePilotingRoll`, "Reactor shut down"), the roll fails, and the mek falls (`doSkillCheckInPlace` 9204-9262). This happens more often than the unconscious case. | `common/moves/MoveStep.java` 2428-2450, 2683-2689, 3111-3117; `common/units/Entity.java` `getBasePilotingRoll` (shut-down branch) | `movement.enumerate_moves`: shut down → stand-still only | legal move, die (after any heat shutdown the unit does not restart from) | T-300 (widened; T-283 folded in) | none: a fixture with a prone shut-down mek at heat 14-19 whose GET_UP is chosen |
| A2 | [read] A mek cannot go down into the infantry-only basement (roll 9 after M3): `Entity.canGoDown` subtracts `enterableBasementDepth`, which is 0 for `ONE_DEEP_NORMAL_INFANTRY_ONLY` unless the unit is infantry. Base subtracted `getDepth()` (1) for every type, but base never produced the type (roll 9 gave NONE, and Downtown declares no basement type), so against base nothing changes. The T-211 port must keep this: `depth(true)` counts the basement (the M3 leaks), and the descent does not. | `Entity.java` 3028-3034, 3039-3126 (`814b2e357f`) | `board.BASEMENT_DEPTH[5] = 1` serves both readers | legal move, rare (Downtown, after the M3 port) | T-211 (port detail) | `test_buildings_inside.py` once roll 9 is ported |

**1. MovePathHandler added-only code.** The ~1,450 statements are mostly reformatting: argument lists rewrapped, `null != x` turned round, `getFirst()`. The real additions are gated off for us.

Reachable for us, no change [read]:
- **Backward elevation-change roll.** It moved into `isBackwardLevelChange` (194-205, used at 4750). `prevHex` / `step.climbMode()` replace `lastHex` / `curClimbMode` and are set from the same values.
- **Running-with-damage roll** (1326-1333). It now loops over `TWRulesPSR.checkRunningWithDamage`, which is the base body with `PLAYTEST_3` off (the default).
- **`continueTurnFromFall`.** The report send changed; nothing else.
- **Tripwires and pitfalls** (4152-4163). These loop over minefields that do not exist, so no dice are drawn.
- **Moved-short notice** (2512). It acts only for a hidden friendly unit.
- **Dead consequences.** The FrankenMek jump record needs an experimental-tech MTF, and the lift-off hex only feeds tainted-atmosphere fire.

Unreachable, by gate:
- elevators (`INDUSTRIAL_ELEVATOR` terrain on none of the five boards);
- climbing, dangling and the climbing PSRs (`tacops_climbing` off);
- the `DEPLOY` step (walk-on deployment off);
- hidden units (no unit is ever hidden);
- charge, DFA and ram (no such step from Princess or the bridge);
- leaping (option off);
- hull down (option off);
- WiGE, aero, VTOL, sideslip, squadrons and LAM;
- infantry, dig-in and fortify;
- cranes, cargo, unload and disconnect (steps never sent);
- IndustrialMek drowning;
- swarm shake-off;
- glider wings;
- fire and magma heat, and exhaust or jump ignition (no fire terrain, fire options off, default atmosphere);
- vehicle backward-level rolls;
- bridge building and rubble clearing.

**2. Entity, Mek, BipedMek, MekWithArms, Compute.** The method bodies changed in 129, 39, 3, 7 and 55 methods respectively. None has a new change in scope; A2 is a port detail.

In-scope refactors, no change [read]:
- **BipedMek.** `isImmobile`; `getWalkMP` (the TW `cumulativeLegDamage` / `getMekMPReduction` / `getMinimumMP`, and the `mp > 0` gate, which matters only with both legs gone).
- **MekWithArms.** `addAttemptStandingPenalties` (TW `standing()` is empty); `getRunMP` through `getMekRunMP`.
- **Entity, per round and per phase.**
  - `newRound`: the added resets are climbing, recon / scan, ghost-target, clearing-woods and gamemaster state, all 0 / false for us. The `sensorCheck` and `ghostTarget` dice keep their order. The climb mode comes from `ClimbingHelper`, the same value for a non-WiGE unit.
  - `newPhase`, `applyDamage`, `setPosition`, `setElevation`, `isLocationProhibited`, `getHeatCapacity`, `getRunMP` / `getSprintMP` and `getEngineCritHeat` are identical after normalisation.
  - The phase eligibility rules are base under TW with `PLAYTEST_3` off.
- **Entity, other.** C3i networking (`c3AllowedWithECM` false; C3i modes default On); `getExtraC3BV` needs two networked Pretas; `checkRunningWithDamage`.
- **Mek.**
  - `newRound`: `sinksOn` is replaced by per-sink On / Off modes. With every mode On (no player ever switches) the count is the same.
  - The heat-sink methods; the jump MP and torso jets in water (`isOperable` adds only "missing", and a torso is never blown off); `getJumpHeat`.
  - `addEntityBonuses`, through `getGyroModifier`: +3, or +1 for a heavy-duty gyro with 1 hit.
  - `destroyLocation`: leg +5. `isPermanentlyImmobilized`: gyro 2 / 3.
  - The omni `addEquipment` slot rule is base verbatim.
  - `isCrippled(checkCrew)` adds crew hits ≥ 4 (`9874f3c4e6`), but only for callers that pass false, and every game caller passes true. T-301 stands.
  - `getEngineCritHeat`, `getStandingHeat`, `canFall`, `getRunMP`, `getSprintMP` and `getHeatCapacityWithWater` are unchanged.
- **Compute, outside the main pass's areas.**
  - `findSpotter`: its LOS block moved verbatim; the attacking-spotter penalty applies without TAG at both revisions.
  - `canSee` (double blind) uses the stored sensor roll.
  - `computeTotalDamage`: the bomb term moved to the caller.
  - The rest is out of scope: charge displacement; hidden-unit stacking; space and aero; Princess's damage valuation (her audit); sensors and visual range; infantry and BA; artillery and bombs; transport. `getConsciousnessNumber` is gone (now `RulesCharts.escalatingFailure`).

**3. Building damage from missed shots.** No change [read]:
- `WeaponHandler.handleSpecialMiss` (543-566) and `bldgDamagedOnMiss` (876-878) are identical. The rule: target inside a building, not infantry, attacker at most one hex away, the shot not an automatic failure.
- The miss branch of `WeaponHandler.handle` / `MissileWeaponHandler.handle` deals `nDamPerHit × hits` to the building. Only a comment and the attack-value report changed.
- `handleBuildingDamage` changed only the infantry damage-class argument.
- `TWGameManager.damageBuilding` changed only for building entities (`AbstractBuildingEntity` criticals) and in report text.
- **Fire mechanics off.** `tryIgniteHex` gains only a jungle branch in `tryClearHex`. `checkExplodeIndustrialZone` needs industrial terrain, which none of the five boards has.
- **Sim.** `firing.miss_hits_building` / `resolve_volley` already apply the rule: the cluster roll on the miss, then the damage to the target's hex.

**4. Deployment and per-round resets.** No change [read]:
- `DeploymentProcessor.processDeployment` moved to `DeploymentServerHelper` (78-275). It does the same steps for a mek: position, facing, elevation, basement roll, collapse check, done / deployed. The WiGE elevation drop is not ours. `doSetLocationsExposure` still follows `entityUpdate`.
- **New in deployment, not reachable for us:**
  - the server refuses a stacked deployment, but the bot's `getFirstValidCoords` already skips stacked hexes (`isBlockedByKnownUnit`, with base's `stackingViolation` when nothing is hidden);
  - the train-footprint test needs towing;
  - the fitness floor of `getStartingCoordsArray` excepts a unit that cannot move;
  - `Board.isLegalDeployment(coords, entity)` widens only outside the deployment phase or for towing.
- **Per round.**
  - `TWGameManager.resetEntityRound` adds magnetic-pulse and skill-modifier toasts.
  - `resetEntityPhase` adds the trailer skip, and searchlights move to a game option that applies only in the dark.
  - Entity, Mek and `Mounted.newRound`: see item 2. Mounted adds directional-mount and bombast resets, neither of which applies to us.

**5. `Board.load` hex parsing.** No change for the five boards [read]:
- `Board.java`, normalised: the only change on the load path is that an unnamed board takes its file name. The rest is deployment centre, tags, flamer fires and `BRIDGE_REPAIRED` removal on collapse.
- `Hex`, `Terrain` and `Terrains`: names 0-59 keep their indices; `bridge_repaired` (60) and `industrial_elevator` (61) are added, and `elevator` is aliased.
- `Building` / `BuildingTerrain`: the basement roll is M3; `BuildingType` gains CF bands used only by the building editor.
- The tokens our boards use (`woods`, `foliage_elev`, `water`, `rough`, `road`, `building`, `bldg_cf`, `bldg_elev`, `bridge`, `bridge_cf`, `bridge_elev`) all parse as before. The files differ in the copyright line only (section 7).

**6. BV helpers outside the three calculators.** No change for our six units [read]:
- **Equipment BV.** The weapon classes of our nine weapon types changed rules references, tech metadata and the `F_AC` / `F_SRM` / `F_PPC_CAPACITOR_COMPATIBLE` flags, but no `bv`.
- **Ammunition.** The creators for IS AC/10, AC/20, SRM 4 / 6, MG (full and half) and AMS, and Clan SRM 4 / 6 and AMS, keep `bv`, shots and rack size. Munition BV moved to `RulesAmmo.getAmmoBVAdjusted`, which returns the base BV for standard ammunition (no base ammo).
- **Other helpers.** `MiscType.getBV` is unchanged, as are the CASE, heat-sink and jump-jet creators. C3i gains On / Off modes. The retractable blade gains the `F_PHYSICAL_WEAPON` flag, read only by the verifier and the UI. `WeaponType.heatAdjustmentForBvCalculation` is set only for prototype lasers.
- **Mek and Compute.** `getGyroMultiplier` and `getArmoredComponentBV` are identical, and `Compute.getTargetMovementModifier` is the main pass's. `Entity.calculateBattleValue` gains `ignoreTAG`, which matters only with semi-guided ammunition.

**7. T-300's shut-down case.** It is reachable: row A1.

**8. Fall-from-above tables** (T-303's scope). No change [read]:
- `TWRulesPhysical.getFallFromAboveTable` is the punch table, front side, as base.
- `fallFromAboveDamage` is the identity, and `TWRulesMovement.getAccidentalFallElevation` returns the fall height.
- `Compute.getAccidentalFallFromAboveDamageFor` = fall height × ceil(tons / 10), unchanged.
- To-hit is 7 + target movement + terrain (tanks automatic), with one 2d6, and the damage lands in 5-point groups. This is the same as base's inline block in `doEntityFallsInto` (base 8990-9030; head `resolveAccidentalFallFromAboveHit` 9462-9520).
- The displacement and the damage type are M6.

**Corrections to the main pass:**
- **M2 / T-300.** The shut-down case is reachable and the more frequent one: A1.
- **T-283** is folded into T-300 and deleted.
- **T-282** is re-filed under Validation and tests as a sim or fixture gap.

