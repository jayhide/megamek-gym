# Upstream Princess audit: what the sim's port must follow (base 486ca1a853 → head 1ead294a6b)

> **Bottom line** — *Upstream Princess changes the sim must port, audited* · kind `scope` · verdict `measured`
> **Q:** Which upstream Princess changes between 486ca1a853 and 1ead294a6b reach 1v1 / 1vN biped TW play, and in what order should they be ported?
> **A:** 18 behaviour changes reach our scope (11 new T-lines, T-330..T-340, besides T-212..T-214); the largest are closing incentive, posture, hold credit, unmoved discounts, heat tolerance. Identity-hash tie gone.

Date: 2026-12-16 · Status: concluded (read-only audit, nothing ported)
Git: megamek-gym `f407fa2`; megamek base `486ca1a853`, upstream head `1ead294a6b`, merged branch `upstream-sync-1215` `6ed0f664b9`

## Question and scope

Step 2 of the upstream sync ([2026-12-16-upstream-sync.md](2026-12-16-upstream-sync.md)): list every upstream Princess
change the sim's port must follow, as the net base → head difference, so step 3 can port them. Scope: 1v1 and 1 vs N
Princess units, biped meks, Total Warfare, the harness's behaviour (`RLGameRunner.princessBehavior()`:
`DEFAULT_BEHAVIOR`, forced withdrawal off; `RLPrincess.useQuickDamageEstimate()` true). Rules outside the bot package
(to-hit, PSR, `PartialCover`, damage) are the rules audit's (`2026-12-16-upstream-rules-audit.md`, T-300..).

Method: `git diff 486ca1a853 1ead294a6b` per file of `megamek/client/bot/princess/` and `client/bot/` (BasicPathRanker,
PathRanker, PathEnumerator, RankedPath, HeatMap, FireControl, WeaponFireInfo, FiringPlan, Princess, PhysicalInfo,
PhysicalCalculator, Precognition, BotClient, behaviour settings, pathfinders, `BulldozerMovePath`), read hunk by hunk
against the sim's modules. The merged branch's copies of the same files were compared where the fork patches them
(the LOS-table short-circuit `getCachedLos`, the damage-at-range cache): no fork patch changes a result below.

Effect class: **most** = most Princess decisions on every board; **some** = a recurring situation (adjacent units,
water boards, a damaged or hot unit); **rare** = states the training games seldom reach.

## Harness facts that decide reachability

- **Quick damage estimate.** `RLPrincess.useQuickDamageEstimate()` returns true, so `calculateDamagePotential` /
  `calculateMyDamagePotential` return `maxDamageAtRange × 0.42` before any guessed firing plan: every change to the
  guessed plan (`predictedMovementHeat` in ranking, `UnderwaterFire` in `guessToHitModifierForWeapon`, direct-fire
  artillery) does not reach path ranking. It does reach the firing phase, which uses real to-hit.
- **Behaviour settings.** `princessBehaviors.xml` / `BehaviorSettingsFactory`: herding renamed mutual support, same
  values. New fields: `combatPosture` = `AUTO` (so `PostureResolver` is live), target priorities (default 3, no
  priority units), `exclusiveMutualSupport` (= old `exclusiveHerding`). No other default changed.
- **Path ranker.** Meks get `PathRankerType.Basic` (`Princess.getPathRanker`, head Princess.java:356);
  `MutualSupportPathRanker` belongs to CASPAR. `followsUnitOrders()` returns false (head Princess.java:1646), so every
  unit-orders branch is inert.
- **Forced withdrawal off.** `ForcedWithdrawalTracker` / `ForcedWithdrawalOrder.BOT_RULES` withdraw only when
  `forcedWithdrawal && crippled`; `HonorUtil` surrenders only with forced withdrawal on. Every withdrawal, honor,
  `NoPathToDestination`-retreat and `mustFleeBoard` change is inert.

## Reachability through the harness's Princess

The harness plays `rl/RLPrincess` (`useQuickDamageEstimate()` true, `rl/RLPrincess.java:82`) on the merged branch,
whose `BasicPathRanker` keeps two fork bypasses. Each row below was checked against them; a change inside a bypassed
path is listed as unreachable and is not a port.

- **Quick estimate** (branch BasicPathRanker.java:664, :776): `calculateDamagePotential` / `calculateMyDamagePotential`
  return `getMaxDamageAtRange × 0.42` before the guessed firing plan. Unreachable: `predictedMovementHeat` in ranking,
  `UnderwaterFire` / partial water / evasion in `guessToHitModifierForWeapon`, the guessed plan's artillery terms.
  Reachable: everything applied around the estimate — the unmoved-enemy discounts multiply it (branch :350, :355), the
  closing incentive and the hold credit read `getMaxDamageAtRange` and the estimate directly, the physical terms use
  `guessToHitModifierPhysical` (not bypassed).
- **Damage-at-range cache** (branch BasicPathRanker.java:262-279): keyed on (shooter id, range) only, ignoring the
  extreme-range and LOS-range flags. The closing incentive calls it with (false, false), ranking with the game's
  options; both are off under Total Warfare, so the cache returns the same values and the closing incentive is
  reachable as written. A TacOps extreme / LOS range option would make the cache serve the wrong value (fork issue,
  not a port).
- **LOS-table short-circuit** (`getCachedLos`, branch :623-652): returns the same `LosEffects` the upstream call would on
  the fork's precomputed boards; no change below depends on it.
- **`rlPhysDump`** (`my` / `their`): upstream removed the kick-only estimates in `9ce93f8d46`, so the dump's fields now
  carry `calculateMyPhysicalDamagePotential` / `calculateEnemyPhysicalThreat` (max of kick, punches, club, the threat
  priced with crits, pilot hits and kill odds, no gate). The stored `princess_physical_states` /
  `princess_sprint_kicks` values are kick-only and gated: not comparable with a new collection field by field. The
  fixtures are re-collected and their assertions rewritten for the general estimates (T-213), not re-pinned.

## Path ranking (`BasicPathRanker.rankPath`, head :1879-2245)

New utility: `-fall + bravery - aggression + closeRangeIncentive - mutualSupport + movement - crowding - facing
- selfPreservation - sprintExposure + positionHold + aerospace - utility·offBoard` (base: `-fall + bravery
- aggression - herding + movement - crowding - facing - selfPreservation - utility·offBoard`).

| Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|
| Closing incentive: for 1 ≤ d < 12, premium = maxDmg@1 + melee estimate (floor(weight/5), mek not prone, walk > 0) − maxDmg@ceil(d); if > 0, + premium × (12 − d)/11. Gated by standoff 0, not withdrawing | BasicPathRanker.java:1037-1059 (`851338cff2`) | absent (`princess.score_move_parts`) | most (the melee term makes the premium positive at almost every range under 12) | T-214 | re-collected `princess_path_states` (rank + new term field in the `rl-princess-debug` dump) |
| Square-up facing: while the closing incentive is > 0 and melee > 0, the facing term faces the closest enemy exactly (bias 0, tolerance 0) instead of median / armour bias with tolerance 1 | FacingDiffCalculator.java:82-97, BasicPathRanker `calculateFacingMod` :1667-1700 | old facing rule (`princess.score_move_parts`) | most | T-214 | `princess_path_states` (`facingDiff` field) |
| Posture AUTO → ATTACK / DEFEND: once per round per board, mean enemy distance from the own-force centroid; over a 3-round window DEFEND at a closing rate ≥ 0.5 hex/round, back to ATTACK at ≤ 0.1; ATTACK with no baseline or no enemy. Stateful across rounds | `PostureResolver` (`360a8086a2`), BasicPathRanker `postureByBoard` | absent | most (any approach over three rounds) | NEW T-330 | none: needs a fixture that dumps the resolved posture per round (`princess_path_states` re-collected with a posture field) |
| Aggression 0 under DEFEND while the unit's current distance to the closest enemy ≤ 15 | BasicPathRanker.java:997-1021 | `closestEnemyDist × 2.5` always | most, whenever DEFEND | NEW T-330 | as above |
| Position-hold credit for a zero-hex path within 15 of an enemy: quality = P(success) × maxDamage × `heatSinkSustainBoost` − damage taken; credit = min(cap × min(q, 15·aggr) + 5, 15·aggr), cap 0.8 DEFEND / 0.4 ATTACK; `DamageProfile` water / dry sustain ratio on a heat-sink (water) hex | BasicPathRanker.java:2140, 2296-2372 (`e6c936dbde`, `b1d72fe9f5`) | absent | most (the stand-still path of every decision near the enemy) | NEW T-331 | `princess_path_states` (stand-still decisions); water hexes: `princess_hazard_states` |
| Unmoved enemy: my damage × `attackerMovementDamageDiscount` (oddsAbove(8 + attacker movement mod)/oddsAbove(8); a sprint gives 0) | BasicPathRanker.java:350, 380-395 (`99e21e1ff3`) | undiscounted (`princess.score_move_parts`, `princess_area`) | most (every decision before the RL unit moved) | NEW T-332 | `princess_path_states`, unmoved-enemy decisions (`tests/test_princess_unmoved.py` style) |
| Unmoved enemy: its damage × `incomingFireTerrainDiscount` (concealment-edge + partial-cover modifier from `HexPropertiesMap`, as an odds ratio at TN 8) | BasicPathRanker.java:355, 412-427 (`b1d72fe9f5`) | undiscounted | most (woods / cover hexes) | NEW T-332 | as above; needs `HexProperties` labels checked against Java per board |
| Physical threat of a moved enemy: max(kick, left + right punch, club), each priced expected damage + crits × weight + pilot hits × weight + kill odds × 1000; no P > 0.5 gate | BasicPathRanker.java:626-645 (`9ce93f8d46`), `PhysicalInfo`, `PhysicalHitTable` | kick only, P > 0.5 gate (`princess_physical`) | some (adjacent) | T-213 | re-collected `princess_physical_states`, assertions rewritten: `rlPhysDump.their` is now this threat, not the gated kick |
| My physical potential: max(kick, both punches, club) at plain expected damage, no gate | BasicPathRanker.java:738-755 | kick only, gated (`princess_physical.my_kick_damage`) | some | T-213 | `princess_physical_states` re-collected; `rlPhysDump.my` is now this value |
| Physical to-hit guess: elevations from the hypothetical state at absolute levels, projected stance height (`PhysicalHitTable.projectedHeight`) | FireControl `guessToHitModifierPhysical` | entity's current elevation (`princess_physical.my_kick_tn`) | rare (elevation differences between adjacent hexes) | T-213 | `princess_physical_states` on a hilly board |
| Sprint path: no own damage (movement discount 0) and −250 (`SPRINT_INTO_THREAT_PENALTY`) when it ends within an enemy's max weapon range | BasicPathRanker.java:925-971 (`928856181a`), :380-395 | own damage scored like any path (zero removed 2026-12-07 to match base) | rare (`allow_sprint` only) | NEW T-333 | re-collected `princess_sprint_states` / `princess_sprint_kicks` |
| Water-entry PSR forgiveness: odds += (1 − odds) × max(0.30, 0.95 − 0.20 (depth − 1)) per "entering depth N" roll; feeds fallMod and `validatePaths`' fall tolerance | PathRanker.java:82, 567-568 | plain success probability (`princess_paths.validate_paths`, `princess.score_move_parts`) | some (water boards) | T-213 → NEW T-334 | re-collected `princess_hazard_states`, `princess_water_jump_states` |
| Water hazard: a zero-step path standing in water pays `waterHazard`; breach weight head / CT 1000, every other location 50 (base: RT 1000 through the `ProtoMek.LOC_TORSO` index collision, which the sim copies); unarmoured locations submerged only when prone add fall probability × weight; elevation < 0 test excludes fall-contingent breaches | BasicPathRanker `checkPathForHazards` / `breachConsequence` (`bd91ca96b7`) | base rule incl. RT 1000 (`princess_hazard`) | some (water boards) | T-213 → NEW T-334 | `princess_hazard_states` |
| `calculateMyDamagePotential` passes `predictedMovementHeat` | BasicPathRanker | — | none (quick estimate returns first) | — | — |
| `isIgnorableEnemy`, `calculateMutualSupportMod`, crowding, movement, bravery, `initUnitTurn`, per-pass caches | BasicPathRanker.java:814, 1622 | — | no change: refactors / renames, read line for line | — | — |
| `findClosestEnemy`: adjusted distance stored, ejected crew only as a fallback | PathRanker | — | rare (only with an ejected crew on the board) | — | — |
| `calculateSelfPreservationMod` distance-to-destination branch; withdrawal zeroing aggression / closing / mutual support | BasicPathRanker | — | none (withdrawal off) | — | — |

## Candidate paths, long-range paths, tie-break, heat map

| Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|
| `RankedPath.compareTo` final key: creation order (`Long.compare(other.creationId, creationId)`, earliest-ranked path wins among full ties) instead of `hashCode() > 0 ? 1 : -1` | RankedPath.java:98-125 (`d280409b14`, `28d686673f`) | `tie_break_key`: uniform pick keyed by `Game.princess_tie_seed` (`princess.py:626`) | some (every tied decision; also makes the training opponent deterministic in ties) | T-212 → NEW T-335 | re-collected `princess_tie_states`; needs the sim's candidate list in Java's `validPaths` order (PathRanker.java:202, sequential loop) |
| `getEntitiesWithLocation`: facings 0..5 (base 0..4, facing 5 missing) for enemy potential locations | PathEnumerator.java:149 | check: `Game._princess_context` end states / `princess_physical.py:482` flank-kick facings | some (unmoved enemy adjacent behind / beside) | T-212 → NEW T-336 | `princess_physical_states` (unmoved flank kicks) |
| Long-range A*: every non-jump water step costs `wadingCost` = max(0, run − walk) + (depth ≥ 2 ? 3 : 1); base added 1 only inside the illegal-step branch | `MovePathTerrainCost` / `BulldozerMovePath` (`bd91ca96b7`) | base rule (`princess_longrange._Search._note_illegal` ~:289-300; jumps `_jump_water` :407 unchanged) | rare (MoveToContact on water boards) | T-213 → NEW T-337 | re-collected `princess_longrange_states` on a water board |
| `HeatMap.getHotSpot`: `shortestRange` initialised from the distance (base set it to the direction) | HeatMap.java:393-399 | copies the base bug (`princess_heatmap.py:245-246`, "sic") | some (herding anchor when several hot spots) | T-212 → NEW T-338 | re-collected `princess_herding_states` |
| `willBuildingCollapse`: mass of others excludes the mover (`getMassOfAllInBuilding(..., entity)`), multi-hex positions, `isAirborne` | PathRanker.java:889, 927 | mover counted once as own + 10 plus others (`princess_paths.will_building_collapse` :585-630): check the mover is not counted twice | rare (Downtown roofs) | T-212 → NEW T-338 | `princess_path_states` on Downtown |
| Long-range paths built lazily (`getLongRangePathsFor`), per-entity lock, deploy-aware start paths, jump MP `getJumpMP()`, backward pass min(walk, walk at gravity) | PathEnumerator | — | no change at 1 g for deployed biped meks without boosters | — | — |
| `getMovePathsAndSetNecessaryTargets`: lock, unit-orders branches; leveling-LOS early return now `result = ...; break` | Princess.java:~4180-4290 | — | no change: the break leaves the switch with the same list | — | — |
| `HeatMap.getHotSpots` rewritten as a stable sort | HeatMap | — | no change: same order | — | — |
| Pathfinders: `MovePathAStarComparator` fewer-steps tie-break (point-to-point ShortestPathFinder only), `PathDecorator` low-gravity caps, `NextStepsAdjacencyMap` boosters, `DestructionAwareDestinationPathfinder` deploy / WiGE | common/pathfinder | — | no change in scope | — | — |

## Fire control (firing phase)

| Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|
| `calcHeatTolerance` = capacity − (heat + heatBuildup + environmental + stealth + engine-crit heat) + 5: this round's movement, stand-up and engine heat now count | FireControl.java ~2483-2560 (`942894f850`) | capacity − heat + 5 (`firing.heat_tolerance` :418) | some (any unit whose weapon heat nears capacity; the 9 live failures of the sync) | T-212 | `fire_plan` fixtures (`tests/test_val_fire_plan.py`), re-collected |
| Kill / crit chance on damage on hit with ≥ (`getDamageOnHit() >= armor + internal`, `> armor`); base compared expected damage (P × damage) with > | WeaponFireInfo.java:1230-1240 | base rule (`firing._make_shot` :600-608, `expected > armor + internal`) | most firing decisions against a damaged mek (the crit / kill terms now fire far more often) | NEW T-339 | `fire_plan` fixtures on damaged targets (`crit_state` traces) |
| Pooled ammo split: a bin shared by N launchers gives each ceil(shots / N) for the conservation threshold; `loadAmmo` tracks shots per bin and drops shots with no ammo left | Princess.java:2243 `calcAmmoConservation` (`d57b1eba80`), FireControl `loadAmmo` | per-weapon `shots_left_for` (`firing.ammo_conservation_threshold`) | some (units with shared bins, e.g. two LRM-15s, as the bins run low) | T-212 → NEW T-339 | `ammo_conserve_trace`, `fire_plan` fixtures |
| `calculateUtility`: `calcThreatMultiplier` / `calcOverkillFraction` | FireControl.java:1661-1690 | `firing._plan_utility` | no change: both reduce to the base functions without priority targets | — | — |
| `guessToHitModifierForWeapon`: `UnderwaterFire`, `PartialCover.isInPartialWater`, evasion, artillery | FireControl.java ~960-1000 | — | no change to ranking (quick estimate); the firing phase uses real to-hit (rules audit) | — | — |
| TSM heat incentive, directional torso mounts, searchlight behind `SEARCHLIGHTS_ON`, artillery collateral / scatter, vehicle kill odds | FireControl, WeaponFireInfo, Princess `calculateFiringTurn` | — | none in scope (no TSM, no directional mount, no searchlight, no artillery, mek targets) | — | — |
| Spot instead of a trivial shot (expected damage < 1.0): see the addendum | Princess.java:2022-2036 | fires every plan | some | NEW T-340 | addendum |
| `calculateAimedShotLocation`: unchanged; `setAttackAsAimedOrCalled` adds `AimedShotLocations.canAimAt` | Princess.java ~2752; `9e76f8316f` | — | no change for mek on mek (`canAimAt` true) | — | — |

## Physical phase and turn-level behaviour

| Change | Java at head | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|
| `PhysicalCalculator` (Princess's physical choice): hit-table elevation comparisons at absolute levels (hex level + elevation); honor check on the target | client/bot/PhysicalCalculator.java | entity elevations (`melee.select_best_physical`) | rare (adjacent units at different hex levels) | T-213 | re-collected `princess_melee_states` |
| `continueMovementFor`: an immobile unit that can still shed heat or jump clear is not abandoned (`canRecoverMobility`) | Princess.java ~3460-4000 | no ejection | none: reached only while falling back (withdrawal off) | — | — |
| `calculateMoveTurn` null-entity guard, `onMovePathChosen` memory, `BotClient` empty move on the last retry, done-ledger logging, abandoned units dropped from `getEnemyEntities` | Princess / BotClient | — | no change in scope | — | — |
| `calculateMoveIndex` (move order): `switch` on type, same factors | Princess.java ~2380 | — | no change | — | — |
| Precognition: one pass per loop in a try block, ECM computed on a copied entity list, more packet types ignored, displacement / ram packets | Precognition.java | — | no change in scope | — | — |
| `initMovement` / `initialize`: unit-orders route planning, memory objects | Princess.java ~4426 | — | no change in scope | — | — |
| Stand-up / prone (`isImmobilized`), shutdown, unjam, morale (`MoraleUtil` 2d6), initiative reroll (now only in INITIATIVE_REPORT) | Princess / BotClient | — | no change (read; same logic) | — | — |
| Deployment: `rankDeploymentCoords`, `DeploymentPlanner`, `EnemyDeploymentZone`, refused-deployment tracking, stacking check | Princess.java ~1430-1700, BotClient | — | none while the harness deploys at fixed hexes; reachable only if a Java run lets Princess pick her hex | — | — |

## New classes: reachability

Reachable in scope: `PostureResolver` and `FormationGeometry.centroid` (posture), `DamageProfile` (hold credit),
`HexProperties` / `HexPropertiesMap` (incoming-fire discount), `PhysicalHitTable` (physical terms), `MovePathTerrainCost`
(wading cost), `CombatPosture`. Not reachable (unit orders off, no such units or options, withdrawal off):
`UnitOrdersBehavior`, `UnitOrdersFollower`, `OrderSnapshot`, `OrderedFacing`, `OrdersRadio`, `RoutePlanner`,
`RouteDistances`, `WaypointDistanceField`, `PhaseLineCoordinator`, `TownLegPlanner`, `Formation*`, `FireReaction`
(orders only), `EscortPlanner`, `Convoy*`, `BankRegions`, `ReconCameraPlanner`, `Aerospace*`, `Artillery*`,
`Emplacement*`, `InfantryActionPlanner`, `MinefieldDeploymentPlanner`, `MutualSupportDeployment`,
`MutualSupportPathRanker`, `SupportEnvelope` (CASPAR), `caspar/Caspar`, `BotFactory` / `AIType` (factory only),
`BotTrainPlanner`, `commands/*` (chat commands), `PriorityTargetChoices` (no priority targets), `ForcedWithdrawalTracker`
(off). Memory only, no decision read in scope: `BotMemory`, `UnitMemory`, `FightMemory`. `UnderwaterFire`: guessed
to-hit only (quick estimate). `DeploymentPlanner`, `EnemyDeploymentZone`, `RefusedDeploymentTracker`: deployment (see
above).

## Run-to-run non-determinism

- **Identity-hash tie: removed.** The final `compareTo` key is a creation counter, and `PathRanker.rankPaths` creates
  the `RankedPath`s in one sequential loop over `validPaths` (PathRanker.java:202). The tied path that wins is the
  first ranked, so the choice depends on the path list's order, which comes from the pathfinders' maps keyed by value
  hashes (`MovePathDestination`; the sim already mirrors that order for the RL list, `movement._java_node_order`).
  No `parallelStream` or executor in the ranking or the enumeration; `PathEnumerator`'s `ConcurrentHashMap`s are keyed
  by entity id and read by id.
- **Left, unchanged base → head, not shown to matter:** the bots draw from the server's static RNG (`MoraleUtil` 2d6 at
  movement start, the 1-in-4 random chat line in `BotClient.changePhase`, the retry sleep), on bot threads; Precognition
  refreshes paths on its own thread (`ensureUpToDate` is called before every move). Whether their interleaving with the
  server's dice ever varies is not established by reading.
- **Conclusion:** seeded live-Princess games should become reproducible on the new Java; that is a prediction to check
  (T-335's validation: the same `--rng-seed` twice against the real Princess, decisions and dice compared). If it holds,
  the coverage-floor seed loops (`tests/sim_validation/coverage.py`) can pin seeds as the dual-bot fixtures do.

## Corrections to the survey and the sync entry

- The survey's "MoveToContact A* wading cost" understates it: base charged walkers 1 only on illegal steps; head charges
  every non-jump water step max(0, run − walk) + 1 or 3 (T-337).
- The breach-weight change also removes the right-torso 1000 the sim copies from base's index collision (T-334).
- The sprint zero the sim removed on 2026-12-07 (base did not have it) is back upstream, with a −250 exposure penalty
  (T-333).
- T-284 (no aimed shot at an immobile mek): `calculateAimedShotLocation` is unchanged and the new `canAimAt` gate is
  true mek on mek, so the cause is upstream of the aim choice; the heat-tolerance change (T-212) alters which plan
  fires and is the first suspect.
- Sync failure D (`TestPrincessDryBin::test_java_princess_fights_on_by_default`, distances): the closing incentive,
  square-up and posture (T-214, T-330) change how she approaches; the first place to look.
- T-212's "kill chance" is the ≥ / damage-on-hit change in `WeaponFireInfo`, now T-339 with the pooled-ammo split.

## Port order

Stored-decision fixtures compare the chosen path per decision, and a decision matches only when every term in its
state is right. The per-term fields of the `rl-princess-debug` / `physk` dumps let each term be checked alone, so:

1. **Fire control, separable** (own fixtures, the only live failures): T-212 heat tolerance, then T-339 (kill / crit
   on damage on hit, pooled ammo). Each validates on `fire_plan` alone. T-340 (spot instead of a trivial shot,
   Princess only) after them, on a single-bot fixture of its own (addendum).
2. **Tie-break, before any decision-level comparison** (T-335): put the sim's candidate list in Java's `validPaths`
   order and pick the first of a tie; retire `princess_tie_seed`. Without it a tied decision cannot be compared.
3. **Rank terms, one batch for decision-level parity**: T-214 (closing incentive + square-up), T-330 (posture,
   aggression under DEFEND), T-331 (hold credit, `DamageProfile`), T-332 (unmoved discounts), T-213 (physical terms),
   T-334 (water), T-333 (sprint), T-336 (facing 5). Port and check each on its dump field; the re-collected
   `princess_path_states` / `princess_physical_states` / `princess_hazard_states` decisions pass only when the batch
   is in. T-330 before T-331 (the hold cap reads the posture); T-214 before T-330's checks (both move aggression-side
   terms on the same decisions).
4. **Separable by fixture**: T-338 (heat-map anchor on `princess_herding_states`; collapse mass on Downtown),
   T-337 (wading cost on `princess_longrange_states`), T-213's physical-phase choice on `princess_melee_states`.

Every item waits for T-208 (cut-over) and the re-collection of the stored sets it names; one retrain after the whole
batch (user rule: batch sim updates).

## Not covered

The five items this section listed (`FiringPlan` / `MultiTargetFireControl`, the ammo-choice helpers, `BotClient`
deployment and minefields, `Precognition` event handling, `HexPropertiesMap` labels) are read in the addendum below.
Still not read line by line: `BotClient`'s minefield deployment (`MinefieldDeploymentPlanner`; the harness gives no
player minefields) and the guessed-plan branch of `FireControl` (`guessFullFiringPlan`, `guessToHitModifierForWeapon`
beyond the hunks above: bypassed by the quick estimate).

## Addendum: fire control, ammo, deployment, Precognition, hex properties

Same method (net base → head diff per file, hunk by hunk, moved code followed), same scope. Files: `FiringPlan`,
`MultiTargetFireControl`, `FireControlState`, `FireControl` (plan construction, utility, heat, ammo, spotting),
`WeaponFireInfo`, `Princess.calculateFiringTurn` / deployment / `continueMovementFor`, `BotClient`, `Precognition`,
`HexProperties`, `HexPropertiesMap`, and the fork's `PrincessFireProxy` on `upstream-sync-1215` (the RL unit's fire
control in the Java harness). Our roster's ammunition (`SUPPORTED_AMMO_TYPES`): standard SRM 6, SRM 4, AC/10, AC/20,
Machine Gun, AMS; no LRM, no MML, no special munitions, no multi-trac quirk, no directional torso mount, no TSM, no
stealth.

**Which phase a change reaches.** Ranking uses the quick estimate (`maxDamageAtRange × 0.42`), so no guessed-plan
change reaches it. The firing phase builds real plans (`buildExact` → `getFullFiringPlan` with real to-hit,
`WeaponFireInfo` with `guess = false`) for Princess (`Princess.calculateFiringTurn`, head Princess.java:1836-2100) and
for the RL unit (`PrincessFireProxy.computeFiringActions`, branch :107-129: best plan, `loadAmmo`, `sortPlan`, the
action vector; no spotting, aimed shots or searchlights). The sim's `firing.best_firing_plan` serves both.

| Change | Java at head (commit) | Sim today | Effect | Tracked | Validation |
|---|---|---|---|---|---|
| **Spot instead of a trivial shot**: after `loadAmmo`, if her plan's expected damage is > 0 but < `MIN_USEFUL_FIRING_DAMAGE` (1.0) and `getSpotAction` returns a spot (any mek can spot: `Entity.canSpot` = active, on board, not sprinting, not evading; an enemy in LOS, the closest, picked by `Compute.randomInt(n)`), she sends the spot action alone, without the plan's attacks. Base sent the attacks and spotted only with no plan (expected damage 0) | Princess.java:2022-2036, FireControl.java:98, 3189-3264 (`53cea81a0d`) | fires every non-empty plan (`firing.best_firing_plan`, `Game._fire_plan`); never spots (`Unit.spotting` never set, T-057) | some (long-range or heavily modified shots: one Medium Laser at TN 10-12, three at TN 12, an MG at TN 9-10); firing phase, Princess only (the RL proxy does not spot) | NEW T-340 (with T-057) | none: the dual-bot `fire_plan` fixtures fire through the proxy; needs her sent actions per firing phase in a dump and a single-bot fixture at long range; the spot's `randomInt` draw shifts the shared dice stream |
| Plan construction: `getFullFiringPlan` (best bin per weapon by expected damage, conservation threshold, `expected > 0`), alpha vs arms-flipped beta strike, `calcFiringPlansUnderHeat` (heat-level table, flip flag dropped on a carried level), `getBestFiringPlanUnderHeat` (first best level, must beat the empty plan), `determineBestFiringPlan` twist loop (`getValidFacingChanges` unchanged) | FireControl.java:2377-2470, 2651-2900, 3072-3150 | `firing._best_plan_for_facing`, `best_firing_plan` | no change apart from `calcHeatTolerance` (T-212) and T-339: the rest is null-check style, `getFirst()`, logging, `ConvInfantry` rename | T-212, T-339 | `fire_plan` |
| TSM heat incentive in `getBestFiringPlanUnderHeat` / `calcHeatTolerance`, directional torso mounts oriented in `determineBestFiringPlan` (`FiringPlan.directionalMountFacings`), scatter friendly damage in `FiringPlan.getExpectedFriendlyDamage` | FireControl.java:2915-2960, 3072-3150; FiringPlan.java | — | none: no TSM, no directional mount, no artillery in the roster | — | — |
| `calcHeatTolerance`: environmental heat (0 at the harness's temperature), stealth heat (none), `predictedMovementHeat` 0 in the firing phase; `heatBuildup` and engine-crit heat as in the main table | FireControl.java:2484-2636 | `firing.heat_tolerance` | as T-212; nothing beyond it | T-212 | `fire_plan` |
| `MultiTargetFireControl`: a missile weapon with no direct shot tries its other mode (`shotInOtherMissileMode`) | MultiTargetFireControl.java:162-218 (`6ae448888d`) | — | none: `Princess.getFireControl` (head Princess.java:1012-1029) picks it only for a multi-crew unit, the multi-trac quirk or the multi-tasker ability; our meks get `Basic` | — | — |
| Ammo choice: `getPreferredAmmo` (validAmmo = the plan's bin first, then switchable bins; cluster / heat / hard-target helpers) | FireControl.java:3737-3900 | `Unit.consume_ammo` (first non-empty bin of the type, template order) | no change: `isSwitchableAmmo` is the old inline predicate; for standard ammo the cluster and heat helpers return null and `getHardTargetAmmo` returns the plan's bin, at base and head alike | — | — |
| `loadAmmo` → `chooseAmmo`: bins tracked by shots promised to earlier weapons of the plan; preferred bin if it still has the shot, else the planned bin, else the easiest other bin above the conservation threshold, else the shot is dropped | FireControl.java:3520-3680 (`d57b1eba80`) | `firing.declare_fire` fires every plan weapon; `consume_ammo` does nothing when the type is dry | rare: only when two launchers share fewer rounds than the plan fires (the Locust's two MGs on its last round; the Trebuchet's SRM 6s on their last); which bin empties first is unchanged (the server reloaded from the next bin at base) | T-339 | `ammo_conserve_trace`, `fire_plan` on nearly dry bins |
| `WeaponFireInfo`: kill / crit on damage on hit (main table); vehicle kill odds, strafing, artillery collateral / scatter, natural-aptitude accessor, cluster damage held as a double (same value) | WeaponFireInfo.java | — | none beyond T-339 | T-339 | — |
| Target choice: `getTargetableEnemyEntities` unchanged; `getAllTargetableEnemyEntities` drops abandoned units; `logTargetScore` | FireControl.java:3274-3400 | — | no change in scope | — | — |
| Deployment hex: `getStartingCoordsArray` (train fit, shuffle by `Collections.shuffle`, not the game RNG), `rankDeploymentCoords` (an `AllowedDeploymentHelper` filter, unit-order branches, the kernel's paths ranked with the new rank terms, `checkPathForHazards` with T-334's water terms), refused-hex tracking, `cannotMove` guards | BotClient.java:1157-1290, 1518; Princess.java:1206-1330, 1668-1830 | not ported: the sim samples the opponent's hex in its zone (`sim/deploy.py`) | none for the harness: every Java validation run pins her hex (`opponent_fixed_coords` → `START_ANY` with a one-hex rectangle, `RLGameRunner.addUnit`), so she has one candidate; a zone deployment's choice changes on water boards but nothing compares it and the sim does not port it | — | — |
| Deployment facing: `getDeploymentFacing` = direction to the first deployed enemy, else the board centre (unit-order branch off) | Princess.java:1333-1360 | `Game.reset`: `round(bearing / 60)` toward the RL unit | no change (same rule as base, moved into a method) | — | `test_unit_template` (deployment facings, sim vs Java) |
| `BotClient` turn handling: one calc thread per turn index, refused-turn restart, empty move on the last retry, the "bot owns everything" `die()` removed, `toggleStealth` replaced by the heat-equipment manager, minefield deployment rewritten, train hitching | BotClient.java | — | none in scope (no stealth, no minefields, no trains; turn plumbing) | — | — |
| `Precognition.run`: a pass that throws is logged and the loop goes on (base: one exception ended the thread for the game); ECM computed on a copy of the entity list taken under `GAME_LOCK` (the fork's `hasECM` skip kept); more packet types ignored; displacement / ram actions | Precognition.java:449-500 (`f4c9905957`) | — | no decision change; see the race below | T-193 (unchanged) | — |
| `HexPropertiesMap` labels the rank terms read: `concealment` = `Compute.getTargetTerrainModifier` for a reference standing `BipedMek` (elevation 0, height 1) on the hex: woods / jungle level when `foliage_elev` ≥ 2 (+ smoke, geyser, industrial, screen); `concealmentEdge` = concealment > 0 and an on-board neighbour with 0 (off-board neighbours skipped); `partialCover` = the hex's water depth is exactly 1 (the hex, not the unit: a bridge deck or a building over it still counts); `heatSink` = water depth ≥ 1. Built once per round per board. `bank`, `elevation`, `overlooks` are read by no reachable term | HexPropertiesMap.java:87-160, BasicPathRanker.java:412-441, 2341-2372 (`9adf3c7c58`) | holds the inputs, not the labels: `Board` terrain `LIGHT_WOODS` / `HEAVY_WOODS` (= Java's woods level on our boards: every woods hex of the five boards is `woods:1` / `woods:2` with `foliage_elev:2`; no jungle, smoke, geyser, industrial, ultra-heavy woods or `foliage_elev:1`) and `Board._depth`; `firing.water_partial_cover` reads the unit's elevation and is the wrong quantity here | most (T-332) / some (T-331) | T-332 (concealment, edge, partial cover), T-331 (`heatSink`) | `princess_path_states` unmoved decisions on BattleForce 2 / Grasslands (woods edges) and a water board; a per-board label array checked against a Java dump of the map |

**The Precognition race (T-233's two unreproducible decisions): the same at head.** `ensureUpToDate` (head
Precognition.java:407-447) is unchanged: it pauses the thread, marks dirty only the units whose (hex, facing) differ from
the enumerator's last known location, and recomputes those; it does not drain the event queue. The movement-phase event
that marks every unit dirty is still handled by the thread in `processGameEvents`, and whether that happens before
`continueMovementFor` pauses it is still a race; `continueMovementFor` still calls `ensureUpToDate` once before ranking
(head Princess.java:3939). The only difference is that a failed pass no longer ends the thread (base: any exception
stopped event processing for the rest of the game, after which every refresh came from `ensureUpToDate` alone), which
removes a source of stale reaches but not the race. The walk-on `unPause` (head :3890) is reached only for undeployed
units.

**Ammunition, per type, 1v1 mek game (scope item 2).** For standard SRM 6 / SRM 4 / AC/10 / AC/20 / MG ammo the bin
the plan scores is the first of `shooter.getAmmo(weapon)` with the best expected damage (unchanged), and
`getPreferredAmmo` returns that same bin at base and head (the target-type helpers find no special munition). AMS is not
in plans (`getFullFiringPlan` skips AMS unless the TacOps manual-AMS option is on) and its ammunition is the server's.
The only difference is `chooseAmmo`'s bookkeeping (row above, T-339).

**Corrections to the main audit.**
- Fire control table: the row that listed "spotting instead of trivial fire" as none in scope ("no spotter") was
  wrong. No friendly spotter or indirect-fire unit is needed: Princess herself spots, and drops a trivial plan to do it
  (T-340). That row now lists only the unreachable items, and the spot change has its own row.
- "Not covered" said `MultiTargetFireControl` is "the friendly units that share targets" in 1 vs N: it is a fire control
  chosen per unit by crew type and quirks (row above); in 1 vs N her units still each use the basic fire control, and
  the damage they share is `getDamageAlreadyAssigned` (unchanged).
- Bottom line: 18 behaviour changes reach our scope, 11 new T-lines (T-330..T-340).
