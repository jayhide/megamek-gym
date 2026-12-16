# Port of the merged Java's fire-control changes (T-212, T-339, T-340)

> **Bottom line** — *Princess's fire control ported to the merged Java* · kind `sim-port` · verdict `in-progress`
> **Q:** Does the sim's fire control match the merged MegaMek's heat tolerance, plan valuation, pooled ammunition and spot-instead-of-fire rules exactly?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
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
  (Princess.java:1928-1940): each ammo shot takes its planned bin (the first usable bin of its type,
  Entity.java:5567-5581) if a round there is still unpromised; else another bin with a round, only if
  `toHitWith` <= 12 and the odds clear the conservation threshold; else the shot is dropped.
  `toHitWith` is the real to-hit on the unit as it stands (no twist, no flip), so a shot the plan
  twists into arc and that must switch bins is dropped (Java logs `LoadAmmo.CauseMiss`).
  Pre-merge: no drop. Sim: `firing._load_ammo`, inside `best_firing_plan`; the expected damage is
  recomputed after it.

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
clears it. Her spot without a plan (`getSpotAction(null, ...)`, T-057) is not ported.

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
