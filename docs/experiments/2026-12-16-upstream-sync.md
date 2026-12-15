# Upstream MegaMek sync: the fork merged, built and run against megamek-gym

> **Bottom line** — *Upstream sync: fork merged on 1ead294a6b, TW pinned, suites run* · kind `validation` · verdict `measured`
> **Q:** Does our MegaMek fork merge onto upstream, build and drive the bridge under Total Warfare, and which sim validation tests then fail, and why?
> **A:** Merged on branch `upstream-sync-1215` (JDK 21). Integration 26/26, stochastic 45/45, validation 221/269: the 48 failures are shifted dice (28), heat tolerance (9), water cover (6), 5 others. Not cut over.

Date: 2026-12-15 · Status: concluded (phase 1 of T-208; nothing ported, main checkouts untouched)
Git: megamek-gym `0ebd8fc`; megamek branch `upstream-sync-1215` `6ed0f664b9` (our `main` `9d1d9e9efe` + upstream `1ead294a6b`, `v0.51.02.1-29`); mm-data branch `upstream-sync-1215` `43d5045934`

## Hypothesis

The survey ([2026-12-15](2026-12-15-upstream-megamek-survey.md)) read upstream without building it. Expected here: the fork merges with about 20 conflicted files, the harness must set Total Warfare, and the validation failures against the new Java are the survey's 14 changes plus a shifted dice stream. Anything else is a new finding.

## Setup

- All work in two new worktrees under the session scratch directory; `../megamek` and `../mm-data` were not touched (only `git fetch` and `git worktree add`). Nothing was pushed.
- megamek: branch `upstream-sync-1215` from `main` `9d1d9e9efe`. mm-data: branch `upstream-sync-1215` at `43d5045934`, the last `origin/main` commit not later than the megamek head (`origin/main` is `8c51d57221`, 15 minutes later).
- megamek-gym: master, read-only use (`--megamek-dir <worktree>`), no sim or test change.
- JDK: upstream needs Java 21 (`build.gradle:7`, `megamek/build.gradle:23`, commit `cc96d51847`). Built and run with OpenJDK 21.0.13 at `/usr/lib/jvm/java-21-openjdk-amd64`, set explicitly.

## Results

### 1. Sync

| | |
|---|---|
| Upstream head taken | `1ead294a6b` (2026-12-14, `v0.51.02.1-29-g1ead294a6b`) |
| Merge base | `486ca1a853`; `main` 97 commits ahead, 3,593 non-merge behind |
| Method | **merge** (`e7224f4aee`), not rebase |
| Conflicts | 20 files, 49 hunks, all resolved by hand |
| Fork delta afterwards | `git diff upstream/main...upstream-sync-1215`: 95 files, +16,526 / −76 (67 files outside `client/bot/rl` and docs) |
| `rl-sprint` | `58f1e61fa3` is an ancestor of `main` (0 ahead): nothing separate to carry |

Why merge: (a) `main` stays as it is, the fallback; (b) the three-dot diff above is exactly the fork's delta, one reviewable diff, where a rebase would have replayed 97 commits through the same 20 files commit by commit; (c) the next upstream update is another merge that conflicts only where upstream moved again.

Commits on the branch: `e7224f4aee` merge, `6b2ed781ae` compile fixes, `6ed0f664b9` Total Warfare pin.

**Conflicts resolved toward upstream (fork change dropped):**

| File | Dropped | Why it is safe |
|---|---|---|
| `client/Client.java`, `HeadlessClient`, `BotClient` constructors | our `loadTilesets` flag | upstream loads tile sets lazily |
| `AbstractConnection.java`, `ConnectionHandler.java` | our `flushError` / `hasFlushError` | upstream fixed the flush deadlock (#8668) |
| `PathEnumerator.java` | our `computeLongestPaths` helper and its `maxMP <= 0` shortcut | upstream's deployment-aware code replaces it |
| `Princess.java` | eight lines of end-of-turn step logging | log only |
| `MoveStep.java` | the `"low-light"` illegal-move reason | upstream removed the branch |
| `BuildingCollapseHandler.java` | collapse record label `top_floor` (always `"hex"` now) | upstream removed `topFloor`; no Python reader |
| `InfantryPathRanker.java`, `TWPhaseEndManager.java` | whole file to upstream | no fork content left |

**Kept fork deviations in Princess** (all were in `main`): the LOS cache with the `LosLookupTable` short-circuit (`BasicPathRanker.getCachedLos`), the quick damage estimate, the damage-at-range cache, the ECM skip in `Precognition` and the `RLDebug` dumps. The automatic merge had broken three things that compiled or nearly compiled: `calculateAggressionMod` (upstream's DEFEND body grafted onto our two-argument signature), an assignment to a `final` in `AddBotUtil`, and `PathRanker` calling upstream's wider `clearState()`. All three were set right by reading both sides.

**Hooks re-seated** (old line in `main` → new line on the branch). Hook call sites outside `rl/` (`grep -E 'RollLog\.|RLDebug\.'`, imports excluded): 123 before, 125 after; the two more are hooks that became two calls where upstream split the code (aimed shot, consciousness).

| Hook | Before | After |
|---|---|---|
| Aimed-shot 2d6 | `Mek.java:2002` | `Mek.java:2824` notes the location; the roll is noted in `TWRulesTarget.checkAimedLocation` (`:81`, new `RollLog.noteAimRoll`) |
| Consciousness rolls | `TWGameManager.java:18488, 18524, 18571` | `RulesPilot.pilotHits` (`RulesPilot.java:94, 139`); one stays at `TWGameManager.java:19246` |
| Wake-up | `TWGameManager.java:18609, 18630` | `:19300, 19321` (target from `getRulesCharts().escalatingFailure`) |
| Initiative record | `:2473` | `:3036` (after upstream's moved `rollInitiative`) |
| Fall facing | `:24720` | `:25130` (after `getRulesPSR().facingChangeAfterFall`) |
| Fall-avoid pilot roll | `:24918, 24926` | `:25334, 25342` |
| Hull-breach roll | `:23431` | `:23799` (after `applyBreachEdge`) |
| Wall event | `:27638` | `:28797` (upstream's `damagedHex`) |
| Ejection | `:28908, 28940, 28947` | `:30249, 30281, 30288` |
| Heat crew-damage source | `HeatResolver.java:931` | `:891` (before `damageCrew` in the `RulesHeat.checkLifeSupportHeat` block) |
| ECM skip | `Precognition.java:455` | `:483` |
| `[rl-mtc-list]` dumps | `Princess.java:3000, 3013` | `:4428, 4453` |
| `rlPhysDump` | `BasicPathRanker.java:2243` | `:3745`; **meaning changed**: upstream removed the kick-only estimates (`9ce93f8d46`), the `my` / `their` fields are now the general physical estimates |
| `MoveStep` reasons, `[rl-bldg-entry]`, `[rl-jump-blocked]` | auto-merge conflict | re-seated in upstream's control flow (`isMovementPossible` wraps `isMovementPossibleInner`) |

**API adaptations in `rl/` and hooks** (compile errors, 11 in all): `Compute.getConsciousnessNumber` → `getRulesCharts().escalatingFailure` (2 sites); `PathEnumerator` fields `bmp` / `jmp` renamed; `sendAmmoChange` gained two arguments (`PrincessFireProxy`); `RLBotClient` gained `setBehaviorSettings`, lost the infantry combat-turn override, and `isUseNaturalAptitudePiloting` moved; `MinimapPanel.getMinimapImageMaxZoom` signature (`ReplayBoardPanel`).

### 2. Total Warfare pin and game options

- **Mechanism.** Upstream's `rules_system` option defaults to `Core Rules` (`BasicGameOptions.java:44-45`) and `Game.rulesManager` is a static that starts as `CoreRulesManager` (`Game.java:133`). `RLGameRunner.initializeServer` now sets the option to `OptionsConstants.RULES_TW` and calls `Game.initializeRulesManager(RULES_TW)` (`Game.java:350`).
- **Runtime check.** `RLGameRunner.verifyTotalWarfare` throws unless the manager is a `TWRulesManager` and the option reads `Total Warfare`. It runs at server set-up and when each game leaves the lounge. Every harness log of the runs below carries both lines: `[rl-rules] initializeServer: Total Warfare (rulesManager=TWRulesManager, rules_system=Total Warfare)` and `[rl-rules] game start: ...`.
- **Other defaults.** Base to head: 262 → 281 options, **no existing default changed**, 6 removed (all were `false`), 25 added.

| Added option | Default | Recommendation |
|---|---|---|
| `rules_system` | Core Rules | **pinned to Total Warfare** (above) |
| `searchlights_on` | true | do not pin (no night games; Princess's searchlight use is gated on it) |
| `allow_game_master`, `infantry_action_committed_units_hold` | true | do not pin (no effect in a 1v1 mek game) |
| `scan_exit_turn` 5, `vp_win_threshold` 0, `ghost_target_mode`, `gm_vote_threshold`, `neural_interface_mode` | as given | do not pin |
| `tacops_climbing`, `tacops_avoiding_shutdown`, `tacops_advanced_scatter`, `tacops_bulldozer`, `tacops_scanning`, `tacops_c3_emergency_master`, `walk_on_deployment`, `use_objectives`, `use_sensor_check`, `vp_sudden_death`, `combat_suits`, `disposable_infantry_weapons`, `bridge_building_engineers`, `infantry_action_defender_withdrawal`, `unofficial_backhoe_clears_rubble`, `unofficial_bridge_repair_engineers` | false | do not pin; for the user to know: `tacops_climbing` and `tacops_avoiding_shutdown` are rules the sim does not have |

Harness pins that were already there are unchanged: fire mechanics off, `tacops_sprint` by argument, forced withdrawal by argument, ejected pilots flee.

### 3. Build

- `./gradlew --no-daemon --max-workers 4 -Dorg.gradle.jvmargs="-Xmx3g -Dfile.encoding=utf-8" :megamek:compileJava -q`: exit 0 on the second attempt (the first gave the 11 errors of section 1), about 45 s.
- Data and classpath: `:megamek:stageDataFiles` copies `../mm-data/data` into the gitignored `megamek/data` (units are now in `mekfiles/unit_files.zip`); `--init-script <megamek-gym>/scripts/write_classpath.init.gradle :megamek:writeRLClasspath` writes `megamek/rl_classpath.txt`. Both ran once, exit 0.
- JDK 17 cannot build or run the branch. megamek-gym starts JVMs as bare `java`, so the default `java` decides.

### 4. megamek-gym against the new Java

All runs: `poetry run pytest -m <suite> --megamek-dir <worktree> --port 64000 -n 0 --trace-workers 4 -v`, OpenJDK 21.0.13, megamek-gym `7d25703` to `0ebd8fc` (docs-only and cache changes in between).

| Suite | Result | Notes |
|---|---|---|
| `-m integration` | **26 passed, 0 failed** (79 s) | the bridge works end to end |
| `-m validation` | **221 passed, 48 failed** of 269 | run in nine file groups, see below |
| `-m stochastic --rng-seed 1` | **45 passed, 0 failed** | three file groups |

Two deviations from the plan, both mine. The integration run peaked at about 11 JVMs for about 15 seconds against a limit of 6, because `tests/test_smoke.py` uses 11 workers whatever `--trace-workers` says (T-286) and I had no live guard yet. The validation suite was first run whole and stopped twice (once by me, once by the guard) when the machine ran short of memory, so it was run in nine file groups under a guard script (at most 4 JVMs seen, at most 7 GB resident for one group); the 269 results are one result per test, no test run twice counted twice.

### 5. The 48 validation failures by cause

How sure each row is: **read** = the Java line was read and explains the number; **trace** = one fixture was re-collected and inspected; **inferred** = the fixture pins a seed and its event no longer occurs, not checked one by one.

| # | Cause | Upstream change | Survey / TODO | Failures | Sure? |
|---|---|---|---|---|---|
| A | Java's dice stream differs for the same seed, so a pinned-seed fixture no longer reaches the event it was pinned for (a head blown off, a crit transfer, a get-up that fails twice, an injection before the first move) | `de6785ff1d` team initiative rolled once a round | survey row 8 ("corpora shift"); T-280 | 28 | read for the commit; trace for `boundary_edge_right`; direct for `test_continued_turn` (first mover of round 1 differs at the same seed); inferred for the rest |
| B | Princess fires fewer weapons: heat tolerance now subtracts movement and unavoidable heat (`FireControl.calcHeatTolerance`, `FireControl.java:2508-2535`) | `d66b5a28ac` | T-212 | 9 | read; plan diffs all show Java firing a subset of the sim's plan after a run or jump. `hot_kill` (no heat check for the survivor) and the two count floors are inferred |
| C | A mek in depth-1 water: +1 to-hit "target has partial cover (water)" in Java's own modifier list | `25f287ed4c` `e072bf2d07` | T-210 | 6 | read from Java's report text in the failure |
| D | Real Princess with a dry bin does not hold the distance the test expects (`TestPrincessDryBin::test_java_princess_fights_on_by_default`) | not attributed; the rank terms of T-214 are the candidates | T-214 | 1 | not determined |
| E | New findings on states the old fixtures never reached | see below | T-281..T-284 | 4 | see below |

**A, the 28:** `test_continued_turn::test_live_java_games_are_the_fixture`; `test_val_fire_exchange`: `TestHeadBlownOff` ×3, `TestCriticalTransfer` ×3, `TestHitTableBoundary` ×3 (`boundary_open` count 42 for 45, `boundary_hill_right`, `boundary_edge_right`), `TestPilotingRolls::test_coverage`; `test_val_pilot`: `TestCrewRollRecords` `[get_up_trace]` and `[water_fall_trace]`, `TestUnconsciousRlUnit`, `TestUnconsciousPrincess`; `test_val_crit_state`: `TestCritStateStepByStep` ×5, `TestCaseUnitDoesNotEject`, `TestLocationLoss`; `test_val_template_gaps::TestAmmoExplosionRemovesTheUnit` ×2; `test_val_leg_loss::TestPilotingRolls::test_damage_roll_target`; `test_val_get_up::TestGetUpRoll` ×3.
The two boundary fixtures show how such a failure can look like a rules difference: at the new dice the Hunchback's pilot is knocked out by a head hit in round 15, the unit no longer turns, Java uses the rear table, and the replay still turns it (left table). The side-table code is unchanged upstream (`ComputeSideTable`, `LosEffects.dividedLeftBetter`). The replay's assumption is T-285.

**B, the 9:** `test_val_fire_plan::TestFirePlanParity` ×5 (jenner, hunchback, trebuchet, preta_hunchback, jenner_hunchback), `TestToHitNumbers[fire_plan_urbanmech]` (6 numbers for a floor of 10), `test_val_fire_exchange::TestFireExchange::test_every_declared_shot_is_compared` (353 for a floor of 407), `test_val_template_gaps::TestFireControlHeatBudget`, `test_val_pilot::TestGameEndPhase`.

**C, the 6:** `test_val_water_cover::TestWaterCover`: `test_exchange_replays` ×3, `test_reports` ×2, `test_coverage`.

**E, new findings (none is in the survey):**

1. **Unconscious pilot and a fall** (`TestCrewRollRecords[legged_prone_trace]`). New Java gives an unconscious pilot an `AUTOMATIC_FAIL` seat-belt roll and resolves it without dice (`TWGameManager.java:25312-25316`, `:25325`); the old code passed the fall's own roll through. The record's target is 2147483646 where the test expects 2147483647. T-281.
2. **Fall-avoid target 12 against the sim's 10** (`TestCrewRollRecords[melee_trace]`): a kick blows off a leg whose hip slot counts as destroyed in the same phase; Java's roll carries +2 hip and +5 leg. The modifier code moved to `TWRulesPSR.legDamageModifiers` (`TWRulesPSR.java:104-131`) with the same structure as before. Not determined whether the old Java gave 12 as well (a sim gap the old seeds never hit) or 10. T-282.
3. **Getting up with an unconscious pilot** (`test_val_leg_loss::TestPilotingRolls::test_getting_up_target_and_replay`): Java records `IMPOSSIBLE`, the sim's `piloting_target` gives the `AUTOMATIC_FAIL` value. T-283, folded into T-300 (an upstream legal get-up, [rules audit](2026-12-16-upstream-rules-audit.md)).
4. **Aimed shot at an immobile target** (`TestAimDecisions[pilot_ko_princess_trace]`): Java's fire control does not aim, the sim's Princess aims at the left torso. `Princess.calculateAimedShotLocation` reads unchanged upstream apart from a leg / swarm gate that does not apply (`9e76f8316f`). Not determined. T-284.

### 6. Survey changes that produced no failure

No live validation case exercises these, so a port has nothing to fail before it and pass after it. Each needs a new case (or a stored-state fixture collected from the new Java):

| Survey change | Suite that should have moved | Result |
|---|---|---|
| Kick / punch rules (both legs' actuators, wet rounding, minimum 1) | `test_val_physical_exchange` (41), `test_val_melee_elevation` | all pass: no fixture has a damaged leg or a wet attacker |
| Short-building cover; inside-building hit table | `test_val_downtown`, `test_val_bridge_fields` | all pass |
| Jump into water: no depth modifier | `test_val_water_jump` (4), `test_val_jump` | all pass; the survey's claim should be re-read against a jump into depth 2 |
| Basement roll 9 | `test_val_bridge_fields` (13) | all pass |
| Princess rank terms, physical and water estimates, tie-break and heat-map fixes | none live (the checks are stored Java decisions under `tests/data/princess_*`) | only D moved |
| Ammo conservation split, kill chance on damage-if-hit | `test_val_fire_plan`, `test_val_ammo` | not separable from B in the plan diffs |

The stochastic suite passing at seed 1 says the sim's dice-consuming rules (damage, crits, heat, piloting rolls, ammunition) still replay on the new Java's dice in those fixtures.

### 7. What the cut-over needs (T-208)

Nothing here was done. In order:

1. **JDK 21 everywhere Java runs**: the workstation default is 21 now; the box image and CI are not checked. megamek-gym launches bare `java` (T-287).
2. **Switch the main checkouts**: `../megamek` to `upstream-sync-1215` (or merge it into `main`), `../mm-data` to `43d5045934` or later; `compileJava`, `stageDataFiles`, `writeRLClasspath` once (section 3).
3. **Re-pin the seeded live fixtures** (cause A; `tests/conftest.py` and `tests/sim_validation/*.py` pin their seeds): seconds of JVM time per game, but a seed search per fixture (T-280).
4. **Re-collect the stored Java records.** All were collected from the old Java and are compared without a JVM, so they keep passing while describing the old rules:

| Stored set | Rebuilt by | Cost (a rough guess, not measured) |
|---|---|---|
| `tools/validation/parity_reference.json` (25,000 Java games) + `docs/experiments/parity_accepted.json` | `outcome_parity.py` Java runs, `reference build`, then `gate --record --causes` | the largest: hours of JVM time |
| `runs/java_corpus/{ce1c938d5f,4df46c5cb8}` → `tests/data/java_corpus_*.json.gz`, `breach_episodes`, `building_states`, `building_probe_states`, `legal_list_states`, `rl_list_legality`, `java_elevation_states` | `tools/validation/java_corpus.py collect / slice / pin`, `building_states.py`, `legal_list_states.py`, `path_legality.py`, `unit_elevation_baseline.py` | hours; expected-count files are re-pinned by hand rule |
| `tests/data/princess_{path,herding,longrange,hazard,melee,physical,readiness,sprint,tie,water_jump}_states`, `princess_sprint_kicks`, `sprint_states` | `tools/validation/princess_*_states.py`, `sprint_states.py` | tens of minutes each; the `physk` dump's fields changed meaning (section 1), so `princess_physical_states` and `princess_readiness_states` need their reader checked first |
| `building_fire_states`, `building_same_attack_states`, `skid_states`, `skid_unit_states`, `water_los_states`, `continued_turn_states`, `physical_trebuchet_jenner_games`, `physical_stream_games` | their `tools/validation/*.py` collectors; the two physical sets from `physical_exchange.game_record` | minutes each |
| `tests/data/damage_timing_obs_probe.txt` | `tools/validation/DamageTimingObsProbe.java` | minutes |
| `megamek_gym/sim/passive_opponent_starts.json` | `tools/analysis/princess_start_hexes.py` (it compares with where Java's Princess parks) | re-measure after the Princess ports |

5. Only then the ports T-209..T-214, as one sim batch, each against the re-collected records.

## Conclusion

The fork merges, builds under JDK 21 and runs megamek-gym's bridge under Total Warfare, verified in every game's log. Against the new Java the sim's dice-consuming rules still replay (stochastic 45/45) and the bridge is whole (integration 26/26). The validation failures are fewer kinds than their count suggests: one dice-stream shift that unpins 28 seeded tests, two surveyed rule changes that show up exactly as predicted (heat tolerance, water cover), one Princess movement difference and four small findings the survey did not have. Most of the survey's changes fail nothing, because no live case covers them: the ports need new cases first.

## Next steps

1. User: decide the cut-over slot and the JDK 21 roll-out (box image, CI); push of the branches is the user's.
2. T-208 cut-over as in section 7, then T-280 (re-pin), then T-209..T-214.
3. T-281..T-285: the four findings and the replay's assumption, each checkable on one re-collected fixture.
