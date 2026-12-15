# Upstream MegaMek since our fork's base: what the sim and the harness would have to follow

> **Bottom line** — *Upstream MegaMek survey: 9 months, Core Rules default* · kind `diagnostic` · verdict `measured`
> **Q:** Which upstream MegaMek changes since our fork's merge base affect rules or Princess behaviour the sim mirrors, or the rl/ harness on a rebase?
> **A:** 3,593 commits behind (9 months); upstream defaults to Core Rules, so a rebase must set TW. Under TW ~47 commits move sim scope (melee, cover, jump-water PSR, Princess ranking); ports wait on rebase T-208.

Date: 2026-12-15 · Status: concluded
Git: megamek-gym `f4748be`, megamek `9d1d9e9efe` (our `main`), upstream `1ead294a6b`, mm-data `40a82b8e4` vs `origin/main` `8c51d57221`

## Hypothesis

Upstream MegaMek has moved since our fork's base. Some of its changes alter rules or Princess decisions that the sim reproduces. They are invisible to us because the sim is validated against our fork, not upstream. Read-only survey: `git fetch upstream`, no merge, no checkout, no recompile.

## Setup

- **Merge base** of our `main` with `upstream/main`: `486ca1a853` (2026-03-13, tag `v0.50.11-667`).
- **Upstream head:** `1ead294a6b` (2026-12-14, `v0.51.02.1-29`).
- **Size:** 5,390 commits since the base, 3,593 of them not merges. Our fork carries 97 commits on top.
- **Unit and board data** live in the sibling `mm-data` repo (fetched the same way): 1,671 commits behind.
- **Mirrored paths:** 1,653 distinct non-merge commits touch them. The paths: `client/bot/princess/**`, PhysicalCalculator, BotClient, `princessBehaviors.xml`, `common/moves`, `common/pathfinder`, board / terrain / building, LosEffects, `common/compute`, `common/actions`, ToHitData, the new `common/rules/**`, weapon handlers and our weapons' classes, Mek / BipedMek / Entity, `server/totalWarfare/**`, AbstractGameManager, `common/equipment`, `common/battleValue`, HitData / CriticalSlot / PilotingRollData.
- **Method:** four areas (Princess, movement and LOS, to-hit and weapons, server resolution and BV). Each was triaged by subject, then the candidate diffs were read. Net base-to-head diffs of the core files were also read, to catch changes spread over many commits. Each change was then checked against the sim module that mirrors it.
- **Scope:** 1v1 biped meks, the six units, the five boards, default options with forced withdrawal off.

## Results

### Counts

| | Commits |
|---|---|
| Upstream since base (all / non-merge) | 5,390 / 3,593 |
| In mirrored paths (non-merge, distinct) | 1,653 |
| Opened and read (diff or net-diff method) | ~160 |
| Behaviour-relevant in sim scope under TW | ~47 (14 changes below) |
| The Core Rules series (relevant only if left on default) | ~35 |

### The finding that dominates: Core Rules is now the default ruleset

Upstream split rule decisions behind a `RulesManager` (`common/rules/`, first commits `cb01c30d96` / `f787764cbe`, June–July 2026), with two implementations:

- `TWRulesManager`: Total Warfare.
- `CoreRulesManager`: the BattleTech Core Rulebook.

How the default is set:

- Game option `rules_system` defaults to **"Core Rules"** (`BasicGameOptions.java:44`, `b9062330e7`).
- `Game.rulesManager` is a **static** field that starts as `new CoreRulesManager()` (`Game.java:133`).
- A TW manager is built only when the option says "Total Warfare" (`Game.initializeRulesManager`, `Game.java:349`, applied from `setOptions` and at lounge end).

What it means for us:

- **Under TW**, the surveyed method bodies reproduce our merge base, apart from the ungated changes in the table below. This covers to-hit, the cluster table, AMS, PSR modifiers, falls, crits, heat, consciousness rolls, skids, water MP, LOS, and BV.
- **Under Core**, a rebased harness with no new option would silently play different rules. A partial list:
  - kick −1 / punch −1 base;
  - mirrored punch table;
  - upper-arm-only actuator penalty;
  - AMS twice per round;
  - first AC crit ignored;
  - standing up costs 0 heat;
  - fall facing 0 or 3;
  - no water-entry PSR;
  - no skids;
  - consciousness rolls deferred to phase end (dice order);
  - capped ammo explosions;
  - water no longer blocks LOS.
- Every validation suite would diverge. The fix is S on the Java side: set `rules_system = RULES_TW` in `RLGameRunner.initializeServer()`, and assert `Game.rulesManager instanceof TWRulesManager` (static: the persistent-JVM reset must keep it).

### Changes that move the sim's scope under TW (ungated, or TW-path fixes)

"Sim differs" means the sim now matches our fork but not upstream.

| Upstream hash(es) | Change | Java file | Sim module | Sim differs | Port |
|---|---|---|---|---|---|
| `a395eb2a06` `22093320a1` `1c3f5e40b3` `4b2c4bd6b3` `eb0c1660ba` `cfe58c88fd` | Kick: actuator to-hit (+2/+2/+1) and damage halving count **both** legs (hip in either leg: 0). Kick in water halves rounding **down** (Jenner 7→3). Minimum damage 1. | KickAttackAction | `melee.py` (`compute_kick_tn`, `kick_damage`), `princess_physical.py` | yes | S |
| `22093320a1` `cfe58c88fd` | Punch: wet arm halves rounding down; minimum damage 1. | PunchAttackAction | `melee.py` `punch_damage` | yes (odd damage, wet) | S |
| `25f287ed4c` `e072bf2d07` | A mek in depth-1 water gets **+1 to-hit** partial cover even when the line gives none (before: hit table only). | ComputeTerrainMods, PartialCover | `firing.py` `compute_to_hit` (water: table only) | yes | S |
| `f94f08f2a0` `2f99eb24bd` `58c29847c1` | Short-building cover needs the mek's top at roof level, so a ground floor of a taller building gives none. It no longer stacks with line cover (+1 only if it raises the modifier). | WeaponAttackAction, ComputeToHit | `firing.py` `short_building_cover` | yes (Downtown) | S–M |
| `c142bf6abb` | Inside-building above/below hit table compares attacker elevation, not firing height (upstream #8905). | ComputeToHit | `firing.py` `inside_hit_table` | yes (sim mirrors the old bug) | S |
| `4407c2de2e` | Jump landing in water: PSR with no depth modifier (was −1 / 0 / +1). Walking entry keeps TW depth modifiers. | Entity.checkWaterMove, TWRulesPSR | `game_movement._resolve_jump_water_psr` | yes (Jenner / UrbanMech, BattleForce 2) | S |
| `814b2e357f` | Basement roll 9 is an infantry-only small basement (depth 0 for meks) instead of none. Collapse bookkeeping follows; dice unchanged. | Building, BuildingCollapseHandler | `game_movement._roll_basement`, `board.py` `BASEMENT_DEPTH` | yes (label; check depth leak) | S |
| `de6785ff1d` | Team initiative rolled once per round, not once per team per round: same distribution, **Java dice stream shifts**. | TWGameManager.rollInitiative | `game.py` `_roll_initiative` | no (behaviour); seeded Java corpora shift | none |
| `851338cff2` `94fd343f3f` `1c9ce6f552` `4bfb1f2a39` | Princess closing incentive `+(maxDmg@1 + tons/5 − maxDmg@range)·(12−d)/11` within 11 hexes. When it is positive, she squares up on the closest enemy (facing tolerance 0, no armour bias). | BasicPathRanker, FacingDiffCalculator | `princess.py` | yes | S |
| `f7b95dd5d2` `e6c936dbde` `4b214db2db` `960350561b` `b1d72fe9f5` `691ebc7f7d` `3883e6e3e6` `1089ee052c` `99e21e1ff3` | Princess position discipline. Posture AUTO→DEFEND when the enemy closes ≥0.5 hex/round, which zeroes aggression within 15. Hold credit for stationary paths. Unmoved-enemy cover and attacker-movement discounts. Heat-sink-water sustain boost (DamageProfile). | BasicPathRanker, PostureResolver, HexPropertiesMap, DamageProfile | `princess.py`, `princess_area.py` | yes (none ported) | L |
| `9ce93f8d46` (+ PhysicalHitTable, PhysicalInfo) | Princess physical estimates. Enemy threat = max(kick, two punches, club), priced with crits / pilot hits / kill chance. Own term = max(kick, both punches). P > 0.5 gate gone. Absolute-level hit tables, also in PhysicalCalculator. | BasicPathRanker, PhysicalCalculator, FireControl | `princess_physical.py`, `melee.py` | yes | M |
| `bd91ca96b7` `2ae45509ca` `78edc18184` `6bb913da3d` `bf0b5b2c91` | Princess water. Water-entry PSR odds get a depth "forgiveness" (fallMod and validatePaths change). Type-aware breach weights (RT 50 not 1000). Fall-contingent breaches. Standing in water pays its hazard. MoveToContact A* wading cost. | PathRanker, BasicPathRanker, MovePathTerrainCost | `princess_hazard.py`, `princess_paths.py`, `princess_longrange.py` | yes | M |
| `d280409b14` `28d686673f` `bd5a63170b` `18babac986` `784453a636` | Princess fixes, four parts. (1) `RankedPath.compareTo` last key = creation order, deterministic: the hash-code stand-in can go. (2) Heat-map hot spot keeps the shortest distance (was a direction: the bug the sim copies, "sic"). (3) `getEntitiesWithLocation` checks 6 facings, not 5. (4) Bridge / building collapse check no longer double-counts the mover on its start hex. | RankedPath, HeatMap, PathEnumerator, PathRanker / BotClient | `princess.py` tie-break, `princess_heatmap.py:239-246`, `princess_paths.py:341`, `princess_paths.py:588-590`; RL list collapse filter (`RLBotClient` copy) | yes | S each |
| `d66b5a28ac` `942894f850` `c383fbb692` `d57b1eba80` `1f0bf0fbd4` `928856181a` | Princess fire control and sprint, in parts. Heat tolerance subtracts movement heat already committed and engine-crit heat. Kill / crit chance uses damage-if-hit with ≥. Ammo conservation splits pooled shots across launchers sharing them (Trebuchet SRM-6s, Locust MGs). `loadAmmo` drops shots with no ammo. Sprint paths score no damage and pay −250 inside enemy range. | FireControl, WeaponFireInfo, Princess, BasicPathRanker | `firing.py:322-335, 418-428, 605-609`, `princess.py:570-574` | yes (sprint part only under `allow_sprint`) | S |

**Unit data and boards:**

- The six unit files changed in mm-data, but only in fluff, metadata, key casing and the engine string ("Fusion Engine(IS)" → "Fusion Engine").
- The TBT-5S's informational `Weapons:` listing was reordered. `MtfFile` skips that block; the critical slots are unchanged.
- The five boards changed only in their copyright line.
- No BV term touching the six units changed (MekBVCalculator: refactors only), so the stored base BVs hold.
- `princessBehaviors.xml` only renames `herdMentalityIndex` to `mutualSupportIndex`, with the same values.

### Rebase risk for our fork and the rl/ harness

Our fork touches 54 non-doc files outside `client/bot/rl/`, and 40 of them also changed upstream.

- **Trial merge** (`git merge-tree`, in memory only) gives textual conflicts in 20 files, counted in hunks:
  - Engine and Princess: TWGameManager 9, MoveStep 10, Princess 9, BotClient 5, BasicPathRanker 3.
  - Client and server plumbing: Client 2, Server 2.
  - One hunk each: build.gradle, HeadlessClient, PathEnumerator, Precognition, MegaMekGUI, MovePath, AbstractConnection, Mek, AddBotUtil, AbstractGameManager, HeatResolver, MovePathHandler, TWPhaseEndManager.
- **Semantic risk** is larger than the textual one:
  - About 120 RollLog / RLDebug hook sites sit outside rl/, 76 of them in TWGameManager (upstream net diff: 5,280+ / 3,711− lines).
  - Several hooked loops moved into `common/rules`: the pilot-hit consciousness loop → `RulesPilot.pilotHits`, fall facing → `RulesCharts.getFacingForFall`, and parts of crits / explosions. A clean textual merge can still drop or misplace a roll record.
  - The roll-log tests (`sim_validation/test_roll_log.py`) and the scripted-RNG suites are the check.
- **rl/ package API:** its 56 imports all still exist upstream except our own `PrincessFireProxy`. A scan of removed public methods found no call that would break. `RLBotClient.willBuildingCollapse` calls the 3-argument `getMassOfAllInBuilding`, which upstream kept (it added a 4-argument overload). Not compiled: a compile against upstream needs a separate checkout, which was out of bounds here.
- **After a rebase:**
  - Set `rules_system = TW`.
  - Recompile, then run the integration, validation and stochastic suites.
  - Re-collect or re-record the stored Java corpora and parity sources whose dice streams shift (initiative), and every Princess-decision corpus.
  - Port the TW-relevant rows above to the sim in the same batch, so that sim and oracle move together.

## Conclusion

Our fork is about nine months and 3,593 commits behind. The largest single change is the ruleset switch. Left unset, a rebase would move the Java oracle off Total Warfare entirely. Set to TW, upstream matches our base for most mechanics the sim mirrors. The exceptions:

- five rule changes, in melee, cover, jump-water PSR and basements;
- one dice-stream shift, in initiative;
- a substantial Princess rework: new rank terms, physical and water estimates, fire-control heat and ammo.

None of these should be ported to the sim before the fork is rebased. The sim is cross-validated against our fork, so porting first would break the parity gate.

## Next steps

1. T-208 (user decision): rebase the fork onto upstream with `rules_system = TW`, then re-validate. The ports below follow it as one sim batch (one retrain, per the batching rule).
2. T-209 melee, T-210 cover, T-211 jump-water PSR and basement: small rule ports.
3. T-212 Princess fixes and fire control (small), T-213 Princess physical and water estimates (medium), T-214 Princess position discipline and closing incentive (large).

Could not determine:

- Whether the infantry-only basement's depth leaks into mek LOS or elevation upstream.
- Whether `isInPlaceAction` (get-up skipping `isMovementPossible`) makes any stand-up legal that the base refused.
- Whether lazily built long-range paths (`0add251ea4`) change Princess's MoveToContact choices.
- Whether Princess's new underwater-fire guess (`447f3470dc`) matters on BattleForce 2.
- Whether rl/ compiles against upstream (not built).
