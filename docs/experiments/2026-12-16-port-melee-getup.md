# Upstream port: melee rules, the immobile get-up, the crippled definition

> **Bottom line** — *Upstream port: kick / punch rules, immobile get-up, crippled* · kind `sim-port` · verdict `ported`
> **Q:** Do the sim's kick / punch rules, a prone immobile mek's get-up and `is_crippled` match the merged upstream Java, pinned by tests that fail before the port?
> **A:** Yes: kick / punch actuators, wet halving and minimum 1, crippled engine+gyro, unconscious get-up / fall records ported, each pinned live (failing before). Java's RL list offers no immobile get-up: the sim matched.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-melee-getup` from `4ab88f4`; megamek worktree branch `upstream-sync-1215` `6ed0f664b9`, then the main checkout `39282d3e55` (same upstream base; JDK 21, Total Warfare pinned)

## Hypothesis

The rules audit ([2026-12-16](2026-12-16-upstream-rules-audit.md), rows P1-P6, M2, A1, T2) read three upstream changes the sim must follow: the kick / punch modifiers and damage (T-209), a legal get-up for a prone mek that is shut down or whose pilot is unconscious (T-300), and `Mek.isCrippled` with engine and gyro hits at least 1 (T-301). No stored or live fixture exercised them, so each needs a live case on the new Java that fails on the old sim.

## Setup

Every live test runs against the merged Java worktree (`--megamek-dir=<sync worktree>`, JDK 21), real Princess, `firing_strategy="none"`. Numbers below are **measured** on this branch unless marked carried over.

## Results

### Kick / punch to-hit and damage (T-209)

Java (new): `KickAttackAction.toHit` adds +2 / +2 / +1 for each upper leg / lower leg / foot actuator not working in both legs (`getLegLocs`, KickAttackAction.java:381-392; kick modifier -2 from `TWRulesPhysical.getKickModifier`, TWRulesPhysical.java:227). `KickAttackAction.getDamageFor` (:114-191) halves rounding down per upper / lower actuator in either leg, returns 0 if either hip is gone, halves the kicking leg's WET damage rounding down (:181-184) and floors at 1 (:188). `PunchAttackAction.getDamageFor` (:391-449) halves per arm actuator, returns 0 for a lost shoulder before the minimum, halves WET rounding down (:436-438) and floors at 1 (:446). Legality is unchanged for a biped (both legs present, both hips).

Sim: `melee.compute_kick_tn`, `melee.kick_damage`, `melee.punch_damage`. Every consumer reads these three functions: the physical phase (`resolve_declared_attack`, the declarations), Princess's choice (`select_best_physical`, `physical_options`, the building options), the RL physical API's options and their facts (`attack_parts`, `physical_option_facts`). No other copy of the rule exists.

Test: `tests/test_val_melee_rules.py` (new). Five live cases with Princess's leg actuators destroyed through server-side `crit_state` and the `rl.debug.melee` dump: legality, to-hit, table and damage of every attack in every dump, exact. Before the port (master's `melee.py`), all five case tests fail (measured): `other_leg` right kick damage sim 10 vs Java 5; `both_legs` 5 vs 2; `minimum` kick to-hit 10 vs 12 and damage 2 vs 1; `wet_kick` 5 / 3 vs 2; `wet_punch` 3 vs 2. Seeded-error controls (the pre-merge to-hit, the pre-merge damage, wet rounding up, no minimum) are caught.

Stored decisions from the old Java that now disagree (`tests/test_princess_melee.py`, `tests/data/princess_melee_states.json.gz`): the Trebuchet seed 6 rounds 7 / 9 / 10 and UrbanMech seed 23 rounds 31 / 32 (a damaged actuator in the leg that does not kick: to-hit, damage, and Princess's choice), and 15 Locust decisions (an arm without upper and lower actuator: old Java 0, new minimum 1). Each is listed in `OLD_JAVA_RULES` and must still disagree, in the tests named, until T-208 re-collects the fixture.

Behaviour: changes only with a damaged leg actuator, a wet attacker or a damage that halves to 0. Princess's physical-phase choice moves with it (same functions). Her path-score kick estimate (`princess_physical.py`) does not read these functions (Java's `PhysicalInfo` uses floor(weight / 5) and FireControl's own guessed to-hit): no change there; its upstream rework is T-213.

### Crippled: an engine hit with any gyro hits (T-301)

Java (new): `Mek.isCrippled(boolean)` "Engine + Gyro hit" is `getEngineHits() >= 1 && getGyroHits() >= 1` (Mek.java:6975; before `== 1` each). `isDmgHeavy` keeps `== 1` for engine and gyro (Mek.java:7122, 7127; unchanged), so engine 1 + gyro 2 moves from HEAVY to CRIPPLED.

Sim: `Unit.is_crippled` (`engine_hits >= 1 and gyro_hits >= 1`). Consumers: `princess_morale.damage_level` (through `is_crippled`: her morale target), Princess's long-range paths (`game_movement` / `reply`: `rl.is_crippled()`), nothing else. No observation field reads it.

Test: `tests/test_val_crippled.py` (new): a gyro-destroyed RL Trebuchet without center-torso armor shot by Princess's Locust until an engine hit; Java's `crippled` flag = `Unit.is_crippled()` at every step. The pre-merge rule is the seeded control and is caught (Java `crippled` true, sim false on the engine 1 + gyro 2+ steps), measured. `test_ammo_rules.py` pins engine 1 + gyro 2 without a JVM.

Behaviour: an engine hit with a destroyed gyro now raises Princess's morale target by one level (damage level 4); with forced withdrawal off nothing else acts on it.

### The immobile get-up (T-300) and the unconscious fall (T-281)

Java (new): `MoveStep.compileIllegal` skips `isMovementPossible` for in-place actions (`isInPlaceAction`: GET_UP, CAREFUL_STAND, GO_PRONE, HULL_DOWN; MoveStep.java:3164-3170), so a prone immobile mek's [GET_UP] compiles; walk MP do not read a shutdown (`BipedMek.getWalkMP`). The server plays it as any get-up (MovePathHandler.java:3123-3150): +1 heat, `checkGetUp` on `getBasePilotingRoll` (IMPOSSIBLE "Pilot unconscious", Entity.java:8892-8895; AUTOMATIC_FAIL "Reactor shut down", :8934-8940), a 2d6 drawn and recorded whatever the target (`doSkillCheckInPlace`, TWGameManager.java:9274-9330), a fall. The pilot's roll after a fall is AUTOMATIC_FAIL "Pilot unconscious" without dice (`checkPilotAvoidFallDamage`, TWGameManager.java:25310-25312, 25322).

What T-300 assumed and what was measured: **the RL list does not offer the get-up**. The bridge's search finds it (pre-filter list: two mp-2 paths on the unit's hex), but its success probability is 0: the automatic base is a finalizer, so `TargetRoll.getDesc` returns "Pilot unconscious" / "Reactor shut down" without the "getting up" that `RLBotClient.getMovePathSuccessProbability` skips (RLBotClient.java:1981-1983), and the fall-tolerance filter drops it. Princess searches nothing for an immobile unit (`getMovePathsAndSetNecessaryTargets`). The sim's stay-only list (`movement.enumerate_moves`) was already Java's; only its comment changed (and the pathfinder was rebuilt for the fingerprint). Java does play the get-up when the bridge's client copy has not yet heard of a knock-out (the observation reads the server's crew, `RLBotClient.crewUnconscious`): `legged_prone_trace` round 3 on the new Java, getting-up target IMPOSSIBLE, roll 11, a fall, the pilot's roll AUTOMATIC_FAIL with no dice, the consciousness roll of hit 4 without dice.

Sim: `Game.stand_up_target` returns an automatic base as it stands (IMPOSSIBLE for an unconscious pilot; before, `piloting_target` collapsed it to AUTOMATIC_FAIL); `crew.automatic_base_avoid_target` gives an unconscious pilot AUTOMATIC_FAIL (was IMPOSSIBLE), `crew.pilot_avoid_fall_damage` takes the hit without dice at AUTOMATIC_FAIL or above, `game_psr.assemble_pending_psrs` keeps IMPOSSIBLE as the roll's own target for an unconscious pilot. Dice and outcomes are unchanged (both values fail, neither draws an avoid die): only recorded targets move.

Tests:
- `tests/test_val_get_up_immobile.py` (new; offsets 191-192): a Trebuchet shut down and fallen (heat 50), then held shut down at heat 16 (walk 2 / run 3) or knocked out (`crew_unconscious`, heat 0). Per decision: Java's list = the sim's = the stay; Java's pre-filter get-ups are `psr` at 0.0; `stand_up_target` is IMPOSSIBLE / AUTOMATIC_FAIL. Seeded error: the sim offering the get-up, caught. Before the port the unconscious case fails (AUTOMATIC_FAIL vs IMPOSSIBLE), measured; the shut-down case passes before and after (it pins unchanged behaviour).
- `tests/test_val_leg_loss.py::TestPilotingRolls::test_getting_up_target_and_replay` (extended): the knocked-out decision is replayed on Java's dice from the list Java's client copy built (the unit conscious) after asserting the sim's own list is the stay; target, fall, and now the pilot's avoid target and roll per fall. The new Java's round-4 fall hits the leg's structure: its critical roll (no slot) is fed too. Before the port it fails on the target (2147483646 vs 2147483647); with only `crew.py` reverted it fails on the avoid target, measured. The `== 10` target check became "the sim's base, at least 10": the new game adds pilot hits.
- `tests/test_pilot_damage.py`: an unconscious pilot's avoid target and hit without dice, no JVM.

T-281 is settled on the same path and deleted. `test_val_pilot::TestCrewRollRecords[legged_prone_trace]` now passes the avoid-target check and stops at a different record: the pilot's total after a hit past 6 is 6 in Java, 7 in the sim (T-360, new).

Behaviour: none in play. Recorded avoid targets of unconscious falls and the getting-up target of an unconscious pilot change value; no action mask, observation, reward or Princess change.

### Stored old-Java fixtures the ported rules change (not re-collected; T-208)

- `tests/test_princess_melee.py` `OLD_JAVA_RULES`: Trebuchet seed 6 rounds 7 / 9 / 10, UrbanMech seed 23 rounds 31 / 32, 15 Locust decisions (T-209).
- `tests/test_princess_herding.py` `OLD_JAVA_CRIPPLED`: Woodland Locust seed 21 rounds 8 / 9, morale damage level 3 in the old record, 4 now (engine 1, gyro 2; T-301). Asserted to still disagree.
- `tests/data/java_corpus_breach_expected.json`: two Downtown Jenner unit states (`topup/downtown_jenner_jenner_s1_1` 12, 14), `crippled: sim True java False`, recorded as residuals of the new mechanism `U-crippled-upstream` (pinned total 2; T-301).
- Seeded sim pin moved: `tests/test_terminal_reward.py` Hunchback heat ending seed 142 → 624 (rescan 0-1000; the test's comment allows it).

### Gates (measured, tree `ee850d3` and later)

- Live validation on the new Java (`/home/jhyde/projects/megamek`, `39282d3e55`, JDK 21): `test_val_melee_rules` 10, `test_val_crippled` 2, `test_val_get_up_immobile` 4, `test_val_leg_loss` 6 of 7, `test_val_physical_exchange` + `test_val_melee_elevation` 44: pass. Failing, all in the sync entry's known list: `test_val_leg_loss::test_damage_roll_target`, `test_val_pilot` ×8, `test_val_get_up` ×3 (T-280 dice stream, T-282, T-284, B); `test_val_pilot[legged_prone_trace]` now stops at T-360 instead of T-281.
- `outcome_parity.py gate --workers 4`: no group moved; no MOVED / BRANCH group.
- `game_hash.py check`: `game_hashes.json` 22 of 320 games differ; `game_hashes_long.json` 3 of 88 (not re-recorded: `test_game_hash` fails on them until the integrated tree re-records).

## Conclusion

The three upstream rules are in the sim and each is pinned live on the new Java by a test that failed before the port: kick / punch (`test_val_melee_rules.py`), crippled (`test_val_crippled.py`), the unconscious get-up and fall records (`test_val_get_up_immobile.py` unconscious case, `test_val_leg_loss.py`). The immobile get-up T-300 described is not offered by Java's RL list or by Princess; the sim already matched, now pinned. Behaviour changes in training: kick / punch to-hit and damage with damaged leg actuators, wet attackers and halved-to-0 damage (Princess's physical choice and the RL physical options follow); Princess's morale damage level with an engine hit and a destroyed gyro. No action mask, observation or reward change.

## Next steps

- T-209 rest: arm actuators through `crit_state`, or T-208's re-collection, to pin the punch minimum live.
- T-360: a crew total capped at 6.
- On the integrated tree: re-record the parity table and game hashes once (not done here).
