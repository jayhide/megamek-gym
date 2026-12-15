# Upstream port: melee rules, the immobile get-up, the crippled definition

> **Bottom line** — *Upstream port: kick / punch rules, immobile get-up, crippled* · kind `sim-port` · verdict `in-progress`
> **Q:** Do the sim's kick / punch rules, a prone immobile mek's get-up and `is_crippled` match the merged upstream Java, pinned by tests that fail before the port?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym branch `port-melee-getup` from `4ab88f4`; megamek worktree branch `upstream-sync-1215` `6ed0f664b9` (JDK 21, Total Warfare pinned)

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

## Conclusion

In progress.

## Next steps

In progress.
