# Port of the merged Java's fire-control changes (T-212, T-339, T-340)

> **Bottom line** — *Princess's fire control ported to the merged Java* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's fire control match the merged MegaMek's heat tolerance, plan valuation, pooled ammunition and spot-instead-of-fire rules exactly?
> **A:** Yes: T-212, T-339, T-340 ported; 11 fire-plan fixtures and a spot fixture exact live, and each pre-merge rule fails them. The tests need megamek `rl-firectl-dump` merged (T-370).

Date: 2026-12-16 · Status: done
Git: megamek-gym branch `port-firectl` from master `f35b93b`; megamek `39282d3e55` (upstream `1ead294a6b` + bridge, Java 21, Total Warfare)

## Hypothesis

The upstream merge changed three things in Princess's fire control that the sim mirrors
(audit [2026-12-16-upstream-princess-audit](2026-12-16-upstream-princess-audit.md), fire-control table and
addendum). Ported as written in Java, one at a time, each live comparison against the merged Java is
exact, and each fails without its rule (measured on the same Java traces, before and after).
Decision rule: a rule is ported when a live case fails without it and passes with it; a rule
that no harness path reaches is proved unreachable from the Java call path and its to-do deleted.

## Method

Tests first, one commit per rule, in the order T-212, T-339, T-340. Live Java games are collected
by the validation fixtures; to separate the rules on identical games, the fixture traces were
pickled once and replayed through the sim with each combination of rules (scratch script, not
committed). The dual-bot fire-plan games are deterministic at a pinned seed (two collections,
identical records).

## T-212: heat tolerance net of this round's heat

Java: `FireControl.calcHeatTolerance` (FireControl.java:2508-2557) = capacity −
`predictUnavoidableHeat` + 5, where `predictUnavoidableHeat` (FireControl.java:2629-2632) = `getHeat()` +
`heatBuildup` + environmental (0) + stealth (0) + `getEngineCritHeat()`. At the firing phase
`heatBuildup` holds this round's movement heat (`HeatResolver.addMovementHeat`, HeatResolver.java:76-112,
called at the end of the movement phase, TWPhaseEndManager.java:157) and the stand-up heat
(MovePathHandler.java:3133, `standingHeat()` = 1 under Total Warfare, TWRulesHeat.java:52); engine-crit
heat is added in the heat phase, so Java adds it here explicitly. Pre-merge: capacity − `getHeat()` + 5.

Sim: `firing.heat_tolerance` = capacity − (heat + `heat.movement_heat` + `heat.engine_crit_heat`) + 5;
`heat.movement_heat` is the movement / stand-up part of `apply_heat`, factored out (same numbers).

Failing before (measured, `test_val_fire_plan.py` on master `f35b93b`): plan mismatches jenner 4,
hunchback 1, trebuchet 3, preta_hunchback 1, jenner_hunchback 4 (13 of 92 phases), plus the UrbanMech
to-hit count floor. On the same pickled traces:

| Rules | jenner | hunchback | trebuchet | preta_hbk | jenner_hbk | total |
|---|---|---|---|---|---|---|
| pre-merge (master) | 4 | 1 | 3 | 1 | 4 | 13 |
| T-212 only | 4 | 1 | 0 | 1 | 0 | 6 |
| T-339 kill / crit only | 6 | 1 | 3 | 1 | 4 | 15 |
| T-212 + T-339 kill / crit | 0 | 0 | 0 | 0 | 0 | 0 |

So the two rules are both needed; neither alone matches.

Other live cases, T-212 alone (measured):

- `test_val_template_gaps.py::TestFireControlHeatBudget` rewritten: it pinned the pre-merge rule (a cold
  Jenner fires 15 heat after a jump and after a walk). Java now fires 12 both times (jump tolerance 12,
  walk 14); the sim's plan on Java's firing-time state equals Java's. Fails on master (Java 12 != 15, and
  the sim's plans add the SRM 4: 2 of 2 mismatched), passes with the port.
- `PLAN_CHOICE_RESIDUE` pins shrink and were re-pinned exactly: `water_from_bank` 4 → 2 lines,
  `deck_from_bank` 4 → 2 (the round-1 SRM 4 shots of both gone; what is left is T-339),
  `upper_floor` (building cover) 2 → 0: the Trebuchet's round-3 SRM 6 was this rule, not the pooled
  ammunition split it was attributed to.
- Not fixed by the sim and not sim rules: `test_val_pilot.py::TestGameEndPhase` (Java-only: the
  survivor no longer reaches heat 14) and the `test_val_fire_exchange.py` declared-shot count floor
  (374 for 407, unchanged: Java fires fewer shots, a coverage floor of Java's games); see below.

## T-339: plan valuation, conservation share, loadAmmo

Java, three rules:

- Kill / crit chance per hit location on the damage on a hit, `>=` for a destroyed location
  (WeaponFireInfo.java:1230, :1239: `getDamageOnHit() >= armor + internals`, `> armor`).
  Pre-merge: P(hit) x damage, `>`. Sim: `firing._criticals_and_kill`.
- Ammunition conservation rates each launcher at ceil(pooled usable rounds / launchers of the type)
  (Princess.java:2263-2274, `countLaunchersSharingAmmo` :2304-2321). Pre-merge: every launcher rated
  the whole pool. Sim: `firing.conservation_shots`.
- `FireControl.loadAmmo` / `chooseAmmo` (FireControl.java:3520-3588, 3603-3642), run before `sortPlan`
  (Princess.java:1928-1940): each ammo shot takes its planned bin (the first usable bin of its type:
  the exact plan, `getFullFiringPlan`, rates every ammo weapon on `Entity.getAmmo(weapon)`,
  FireControl.java:2417-2419, Entity.java:5567-5581) if a round there is still unpromised; else another bin with a round, only if
  `toHitWith` <= 12 and the odds clear the conservation threshold; else the shot is dropped.
  `toHitWith` is the real to-hit on the unit as it stands (no twist, no flip), so a shot the plan
  twists into arc and that must switch bins is dropped (Java logs `LoadAmmo.CauseMiss`).
  Pre-merge: no drop. Sim: `firing._load_ammo`, inside `best_firing_plan`; the expected damage is
  recomputed after it. Not the weapon's linked bin (review): `loadWeapon` moves the link and it
  persists across rounds, but only the guess paths plan with it (FireControl.java:2058, :2207).
  Measured on the dump's new `ammo_linked` (megamek `rl-firectl-dump`): in eight 15-round pooled
  Trebuchet games (seeds 1-8) the first-usable rule plays 1 of 186 plans unlike Java (a to-hit gap,
  T-374) and a linked-bin rule 15; `test_val_fire_plan.TestLinkedBinDoesNotDecide` pins it on the
  pooled fixture (round 3: the SRM 6 on different bins, twisted, Java drops the second launcher).

New fixtures (`FIRE_PLAN_FIXTURES`, conftest ports 180-182): `fire_plan_trebuchet_pooled` (one round
in each SRM 6 bin), `fire_plan_trebuchet_last_round` (one round in all), `fire_plan_locust_pooled`
(two machine-gun rounds), bins re-filled at every movement decision. The injection is deferred for a
dual-bot unit (`RLBotClient.applyDeferredInjection`, start of its next movement turn), so the
observed bins can be wrong at the volley: a first probe on the observation's ammunition left 5
mismatches that were all one owner per game. The fixtures therefore read Java's bins at the volley
from a new report field, `ammo_shots` (megamek branch `rl-firectl-dump`, below), and skip with that
reason on a Java build without it. The same branch reports `heat_buildup`; the validator checks it
equals `heat.movement_heat` of the rebuilt unit (it showed the stand-up heat of a unit that got up,
which the rebuild now counts).

Measured on one set of pickled traces of all 11 fixtures (`ammo_shots` build), plan mismatches with
each pre-merge rule switched back alone (`fire_plan.PRE_MERGE_FIRE_CONTROL`, the seeded-error controls
of `TestPreMergeRulesAreCaught`):

| Rules | mismatches | where |
|---|---|---|
| all ported | 0 | |
| pre-merge tolerance (T-212) | 15 | jenner 6, hunchback 1, trebuchet 3, preta_hbk 1, jenner_hbk 4 |
| pre-merge valuation | 6 | jenner 4, hunchback 1, preta_hbk 1 |
| pre-merge conservation share | 3 | trebuchet_pooled 2, locust_pooled 1 |
| no loadAmmo drop | 13 | trebuchet_pooled 3, trebuchet_last_round 10 |
| T-212 commit `f6ed8f2` (the three T-339 rules pre-merge) | 22 | |
| master `f35b93b` (all four pre-merge) | 29 | |

Live, `test_val_fire_plan.py` on the `rl-firectl-dump` build: 40 of 41 pass; the one failure is the
UrbanMech to-hit count floor (6 for 10, the same on master: Java-side coverage, T-352). On the main
checkout (no `ammo_shots`): 28 pass, 12 skip (the shared-bin fixtures and the controls that need
them), the same UrbanMech floor fails. Water / building cover: every `PLAN_CHOICE_RESIDUE` line is
gone (the pins are now empty), `TestOldRules` passes. Unit pins: `test_fire_control.py::TestAmmoRules`.

Behaviour change of the RL unit's own automatic fire (it uses the same plan, as Java's
`PrincessFireProxy` does, which also runs `loadAmmo`): a shot no bin can supply is no longer
declared (before: declared and the round not spent), and shared-bin launchers are rated at their
share. Size: only on the last rounds of a shared bin.

## T-340: a spot action instead of a trivial shot

Java (Princess.java:1934-1940, 2050-2065): with a plan whose expected damage is above 0 after
`loadAmmo`, Princess asks `FireControl.getSpotAction(plan, ...)` (FireControl.java:3189-3264) and, when it
returns one and the plan's expected damage is under `MIN_USEFUL_FIRING_DAMAGE` = 1.0
(FireControl.java:98; and firing would not switch on TSM, none in the roster), sends the spot action
alone: no weapon attack, no torso twist or arm flip. The server marks her as spotting
(TWGameManager.java:10538), +1 on her physical attacks that round; `Entity.newRound` clears it
(Entity.java:8145). None of `getSpotAction`'s refusals applies to a mek with such a plan (not spotting
yet, can spot: active, not sprinting or evading, no haywire pod; expected damage under 1.0; her target
is in sight). The RL unit's fire (`PrincessFireProxy`) never spots. Pre-merge: she fired every plan.

Sim: `firing.spots_instead_of_firing(plan)`; `Game._fire_plan` gives Princess an empty plan when it
holds (so the firing report, the resolution and `_torso_after_firing` see no attack and no twist) and
`_resolve_firing` sets `Unit.spotting`, which `melee._common_modifiers` already reads; `clear_turn_state`
clears it. Her spot without a plan (`getSpotAction(null, ...)`, T-057) is not ported. Java draws
`Compute.randomInt(closest targets)` on every spot (FireControl.java:3256), the sim nothing: harmless
to the validation, whose replays route Java's logged rolls by record (`fire_exchange`, `crew_rolls`,
`breach_replay`, per-event `ReplayRng`) or, the one raw-stream replay (`physical_stream`), search each
phase's position between initiative records; a replay that counts the raw stream would part one draw
per spot (T-376).

Reachability: Java's dual-bot games run `PrincessFireProxy`, so the rule needs a single-bot game
against the real Princess, and her attack vector was in no report. The `rl-firectl-dump` branch
records it (`RLPrincess.sendAttackData` -> `roll_log.fire_actions`). Fixture `princess_spot_trace`
(conftest port 183; RL Trebuchet holding without fire, Princess Locust; seeds until a spot instead of
fire and a volley are both seen). Validator `fire_plan.validate_princess_fire_trace`: per phase the
weapons she sent and whether she spotted, against the sim on her firing-time state.

Measured on a probe of four single-bot games (Princess Locust, Trebuchet, Jenner, Hunchback against a
holding Trebuchet, seed 1, 22 firing phases): all 22 equal with the port. With the pre-merge rule (fire
every plan) the Locust's round-4 phase differs (one medium laser at 7 hexes, expected 0.83: Java spots,
the pre-merge sim fires); that is the fixture's control `test_firing_every_plan_differs_from_java`. 5 of
the 22 phases are spots without a plan (T-057), compared on the weapons only (none sent, both sides).
Unit pins: `test_fire_control.py::TestSpotInsteadOfTrivialFire` (the same Locust state through
`Game._resolve_firing`; the RL unit still fires its 0.83 plan).

`test_val_pilot.py::TestGameEndPhase` (failing on master, Java-only): with the merged kill valuation one
medium laser kills the glass target and the survivor ended under heat 14; the fixture now injects heat
27 at seed 12 (heat 17 at the heat phase, shutdown roll 2 < 4, the reactor-shutdown piloting roll
exercised again), passing on both Java builds.

## Stored Java sets and trajectory pins

The stored Java corpora were collected on the pre-merge Java, so their fire states now differ from the
sim (measured, unit suite after T-340: 6 `test_java_corpus` and 8 `test_java_corpus_breach` slices,
`test_buildings_fire` `same_building_apart`, `test_overshoot_replays[fire]` and its control). They
replay under the pre-merge fire control, test-side: `pre_merge_rules(..., fire_control=True)` (the
default; `tests/sim_validation/pre_merge.py`, the rules of `fire_plan.PRE_MERGE_FIRE_CONTROL`, the
spot rule in `game_combat` as well), the same switch the cover / jump rules use (T-350; remove with
T-208's re-collection). Exact counts of what the merged fire control alone moves on the records:
`test_java_corpus` 42 fire states, `test_java_corpus_breach` 14 (new
`test_the_merged_fire_control_differs_on_the_record`); the cover / jump counts (32 + 65, 31) are kept
by applying the old fire control in their test.

Sim-only seeded games are new trajectories (Princess's plans change); re-pinned, each with a history
comment: `test_damage_timing` (seeds 14, 71), `test_observation_order` (the terminal step's reward is
checked as the growth of the components, the win's 1.0 included, instead of `>= 1.0`: Princess's
last volley now costs 2.2 on that step), `test_terminal_reward` (cap-3 cell seeds 0-19; late endings
Hunchback 119 punch / 385 heat, Jenner 151, UrbanMech 243), `test_melee_variants` (seeds 0-7 / 0-4),
`test_pred_reply` (`test_info_fields`: a generator per seed, window 23-32; oracle-hex block 351 first
decisions, 349 valid / 22 with a fall), `test_reply` sprinting (37 compared rounds, 5 sprints),
`test_outcome_parity` legged Princess (seed 250, round 14 of 32). `test_unit_elevation::test_whole_games`
(Downtown, Locust v Jenner) now reaches a skid stopped by a building, which leaves the unit inside at
elevation 0, as Java does (TWGameManager.java:5131, :5404-5405, :5417-5418): the test's seat invariant
now has the sim checker's exception, a unit inside a building hex at a level inside it.

## Gates

Parity gate (`outcome_parity.py gate --workers 4`, tree `8100d04`, measured): one BRANCH, one MOVED,
the former MOVED `park3-13` now ok (move +4.8).

- BRANCH `princess__jenner_v_jenner__woodland__park6-5`: WIN gap -4.0 -> -15.5, LOSS +4.5 -> +16.0.
- MOVED `dual__jenner_v_jenner__battleforce2`: WIN gap +5.0 -> +10.2.

Cause, measured with the same gate on those two groups: with the whole pre-merge fire control switched
back both are `ok` (moves +0.8 / +0.7), so it is the port; the Java cells were collected on the
pre-merge Java (their re-collection is T-208), so the sim moves away from a stale reference. By rule:
the heat tolerance (T-212) alone switched back leaves moves -4.8 / -2.5 (both ok); the T-339 rules or
the spot rule alone switched back leave the BRANCH. The Jenner's jump heat now counts against her
tolerance, so both Jenners fire less.

Game hashes (`game_hash.py check`, not re-recorded): 196 of 320 games and 48 of 88 long games differ.

Unit suite `-n 6` (tree with every re-pin, measured): 3,807 passed, 29 failed: 27 `test_game_hash`
(not re-recorded), `test_heat_capacity[Preta]` (T-291), `test_unit_elevation` Downtown Locust v
Jenner (the test's invariant, fixed after review). `ruff` clean; tracking-doc tests pass.

Live, on the `rl-firectl-dump` build (measured; `test_val_fire_plan`, `test_val_fire_exchange`,
`test_val_pilot`, `test_val_water_cover`, `test_val_building_cover`, `test_val_template_gaps`,
`test_val_ammo`): 139 passed, 24 failed. Of the known failures these files held on master, now passing:
`TestFireControlHeatBudget`, `TestGameEndPhase`, and 5 of `test_val_fire_plan`'s 6 (the UrbanMech
to-hit floor stays, T-352). Unchanged known: `test_val_fire_exchange` 13 (T-352 / T-280 / T-285),
`test_val_pilot` 6, `test_val_template_gaps::TestAmmoExplosionRemovesTheUnit` 2 (T-280),
`test_val_ammo::TestPrincessDryBin` (Java-only, the same distances on master). New: `test_val_pilot`
`TestCrewRollRecords[melee_trace]`, a real-Princess game that reached a kick blowing a leg off and the
fall-avoid target after that automatic fall (Java 12, sim 10): a crew-rule gap met by chance, T-373.
The whole validation suite was not run.

## Conclusion

The three to-dos are ported and pinned live, each by a seeded-error control that fails on the
pre-merge rule (measured above); T-212, T-339 and T-340 are deleted. The new live tests need the
megamek branch `rl-firectl-dump` (additive reads only: `ammo_shots`, `heat_buildup`,
`roll_log.fire_actions`), which must be merged into megamek `main` and compiled (T-370); on the main
checkout they skip with that reason. Behaviour changes: Princess's plans (all four rules) and the RL
unit's own automatic fire (the same plan: T-212, T-339; not T-340). The observation and the reward
move with the plans: the `ExpectedDamage` reward counts only planned weapons
(`game_combat._apply_heat_filter` marks the rest `can_fire=False`, `reward._calc_expected_damage`
skips them), so T-212 / T-339 change both sides' expected damage and a spotting Princess's weapon
term is 0; the expected-damage planes of both reply blocks (`reply.expected_damage` ->
`select_weapons_under_heat` on ghosts, whose movement now counts against the tolerance) shift too.
Her expected melee in that reward now carries the spot's +1 (fixed after review: Java sets the
spotter in the firing phase and her physical to-hit reads it, PhysicalAttackAction.java:253; the
reward's melee term already reads the plan's twist and fired arms, so the spot belongs with them;
`test_fire_control.py::TestSpotInsteadOfTrivialFire::test_reward_melee_term_carries_the_spot`). Size on whole games: the parity
gate above (two Jenner groups move against the pre-merge Java references) and the game hashes (196 of
320, 48 of 88 differ); the RL unit's share was not measured separately.

## Next steps

- T-370 merge the Java branch; T-208 re-collect the parity cells and corpora, then drop the
  `fire_control` switch (T-350).
- T-057 (spot without a plan) is now cheap with `roll_log.fire_actions`; T-371 the reply oracle.
