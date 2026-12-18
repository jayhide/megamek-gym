# Validator audit: which sim-vs-Java checks compare nothing, or much less than their names claim

> **Bottom line** — *Validator audit: blind checks and seeded sim errors* · kind `validation` · verdict `measured`
> **Q:** Which checks of the sim-vs-Java suite pass while comparing nothing, and which seeded sim errors does the whole suite miss?
> **A:** Initiative and heat checks now replay the sim; the rest are named harness checks. Java comparisons catch 23 of 25 seeded errors (1 sim-only, 1 equivalent). Prone arm fire differs (T-934).

Date: 2026-12-17 · Status: concluded (three time-boxed sessions; the second, below, finished the seeded errors and T-930 to T-933; a third audited move identification after a fall)
Git: megamek-gym `validator-audit` from `t802-falls` `47cbda1`; megamek `6463b6e96d` (read-only); third session `replay-move-id-audit` from master `892adbdd`

## Question

`47cbda1` found that one leg of `validate_firing_vs_roll_log` had compared 0 items on every trace for months, and
that seven validators skipped the observation that ends a game. Which other checks of the suite pass while
comparing nothing, or much less than their name claims? Then, the suite's sensitivity: for each main rule area,
which tests catch a small seeded error in the sim?

## Method (all numbers below are measured)

- **Line counts, not reading.** A private pytest plugin (`vaudit_plugin.py`, scratch; `sys.settrace` on every file
  under `tests/` except `conftest.py`, keyed by test id) counted how often each line ran during the
  **validation** suite (362 tests, 2 JVMs, 40 min), the **stochastic** suite at `--rng-seed 1` (45 tests) and the
  **55 stored-record unit files** that import `tests/sim_validation` (1,616 tests). Not run: the integration suite
  (smoke tests, no validators). An AST pass (`analyze.py`, scratch) lists for every function of
  `tests/sim_validation/*.py` and `tests/test_val_*.py` its calls, each loop's body count, each `continue` /
  `return` / `pytest.skip` count and each comparison line (an `if` whose body appends an error, an `assert`),
  plus its executable lines never reached. Every flagged line was then checked by hand.
- **Does it reach the sim at all.** A static pass followed every validator's names into `megamek_gym` imports
  (through same-module helpers); the "Java-only" verdicts below were then read by hand (several import only
  `Location` / hit tables from `sim.unit`).
- **Seeded errors.** A second worktree at `47cbda1` carries 14 one-line sim errors behind `VAUDIT_MUT=<name>`
  (`apply_mut.py`, scratch; the list is the table's first column), each run against the stored-record unit set,
  and for the ones it missed against the validation and stochastic suites on the same Java traces (the
  baseline run's traces pickled and replayed, so no JVM was needed for the 145 `_all_traces` games;
  `--maxfail=1`: a "caught" names the first failing test).

## Results: what each check compares

Counts: items compared over the three suites (validation + stochastic seed 1 + stored-record unit tests), in the
unit the check compares. "Java-only": the check compares Java's record with Java's record or with arithmetic in
the test, never with sim code, so no sim error can fail it.

| Check (file:function) | Compared | Skipped (where, why) | Verdict |
|---|---|---|---|
| test_legal_moves `validate_legal_moves` | 879,551 (hex, facing) moves in 3,065 lists | none | sound |
| test_los `validate_los` | 16,357 hex pairs | none | sound |
| test_move_features `validate_move_features` | 10,729 moves, 53,645 features | none | sound |
| test_obs_features `validate_obs_features` | 5,236 features | none | sound |
| test_to_hit `validate_distances` | 10,729 | none | sound |
| test_firing `validate_firing_single_round` (+ downtown) | 260 weapons (patrol), 360 (downtown) | 4 rounds: unit dict missing | sound |
| test_firing `validate_firing_vs_roll_log` | 42 attacks (17 heated, 7 damaged, 17 empty-bin, 1 unit) | `continue L534` 56 steps without attacks; 120 other-owner report rows | sound since `47cbda1` |
| fire_plan `validate_fire_plan_trace` | 1,472 plans | 190 weapons not in plan (by design) | sound |
| fire_plan `_compare_to_hit` | 1,996 of 2,698 weapons | 702 Java-impossible (by design); **silent `return` on a weapon-count mismatch and silent skip when the sim calls a Java-fireable weapon impossible**: both 0 | partly blind, **fixed** |
| fire_plan `validate_princess_fire_trace` | 21 weapons (3 calls) | 3 | sound, thin |
| fire_exchange `validate_fire_exchange_trace` | 320 exchanges, 89,509 unit fields, 1,146 declarations | 114+118+155+137 (no report / no Java state, by design); AMS spent-shots line never reached | sound |
| physical_exchange `validate_physical_trace` | 5,741 phases, 68,538 state fields | 648+546 (no attack / records only); `cmp L959` (records-only error echo) 0 | sound |
| breach_replay `compare_end` | 28,552 end states | 474 early returns, 6,808 locations not lost | sound |
| corpus `compare_moves` / `compare_fire` / `compare_plan` / `compare_units` | 6,710 / 9,990 / 10,976 / 2,496 states | by design (pinned classes) | sound |
| crit_slot_stream `check_game` | 155 rolls in 61 games | 72,336 slots not hit | sound |
| test_crit_state `validate_crit_state_trace` | 616 slots, 308 fields | none | sound |
| test_ammo `validate_ammo_trace` | 70 bins x 10 fields | 70 of 560 slot rows (no ammo) | sound |
| test_ammo `validate_crippled_trace` | 429 | 18 | sound |
| test_unit_template `validate_unit_template` / `validate_heat_sinks` / `validate_initial_facing` | 105 / 6 / 2 | none | sound (`initial_facing`: T-884) |
| test_board `validate_board` | 1,088 hexes | none | sound |
| test_roll_log `validate_hit_locations_trace` | 132 locations | 4 | sound (tables are the sim's) |
| test_roll_log `validate_aim_decisions` | 145 | 9 | sound |
| water_cover `compare_reports` / `compare_plans` | 829 / 4 | 287 / 0 | sound; `compare_plans` asserts its own `>= 4` |
| test_heat `validate_heat_generation` | 9 (Preta) + 12 (jump) + 12 heated + 3 damaged + 12 Jenner rounds | 26+38 (other bot / first round, by design) | **Java-only** (hand formula), **fixed**: sim leg added |
| test_heat `validate_weapon_heat_vs_roll_log` | ~4 steps | 41 of 51 steps (no attacks); flags only roll log > report | Java-only, partly blind |
| test_heat `validate_heat_trace` / `validate_initial_heat` / `validate_shutdown_consistency` | 37 / 1 / 67 | — | Java-only |
| test_roll_log `validate_heat_checks_trace` | 1 heat roll (10 of 15 condition lines never reached) | — | Java-only, near blind |
| test_roll_log `validate_psrs_trace` / `validate_initiative_trace` / `validate_roll_log_step` / `_trace` | 5 / 10 pairs / 38 / 53 | — | Java-only |
| test_roll_log `validate_physical_attacks_trace` | 11 attacks | — | Java-only (damage from `tons / 5` in the test) |
| test_roll_log `validate_crits_trace` | 29 | 1 | Java-only (roll ranges) |
| test_damage `validate_damage_step` / `_trace` | 50 deltas; side-effect lines 0 | — | Java-only |
| test_damage `validate_damage_vs_roll_log` | 5 of 20 attacks | 15 (`continue L253`) | Java-only, thin |
| test_crits `validate_crit_step` / `_trace` | 204 / 34 | `cmp L119` 0 | Java-only |
| test_psr_falls `validate_psr_fall_trace` / `_with_roll_log` / `validate_gyro_destroyed_implies_prone` / `validate_hip_mp_reduction` | 80 rows; stand-up check 0; with roll log: 0 falls compared | — | Java-only, near blind |
| test_psr_falls `validate_no_elevation_psr` | 16,269 moves | 264 | sound (calls `enumerate_moves`) |
| policy_inputs `compare_inputs` / `compare_masks` | 697 / 4,980 | — | sound (comparators of sim output) |

No check other than the one `47cbda1` fixed compared **zero** items on a real run; every loop of every
sim-reaching validator iterated. The two silent branches found in `_compare_to_hit` were never taken, so the
fix changes no count. What the audit did find is a class: **21 trace validators** (rows marked Java-only) read
only Java's observations and roll log and check them against each other or against a formula typed in the
test. They are harness-consistency checks; a sim rule error cannot fail them, whatever their names
(`TestHeat`, `TestDamage`, `TestCrits`, `TestPSRFalls`, `TestRollLog` initiative / PSRs / heat checks, physical
damage). The sim's side of those rules is covered, where it is, by the replays (fire / physical exchange,
breach, corpus, crit stream).

## Results: seeded errors

One line each in the sim (worktree at `47cbda1`); unit = the 55 stored-record unit files, val = the validation
suite on the stored traces (own-JVM files left out unless named), sto = the stochastic suite on its seed-1 traces. The rows not run here, and a second error per area, are in "Second session" below.

| Area | Seeded error | Caught by (first failing tests) |
|---|---|---|
| to-hit | prone target adjacent -1 instead of -2 | unit: `test_buildings_same` floor duel, `test_buildings_fire` duel replay |
| to-hit | TMM 5-6 hexes bracket ends at 5 | unit: `test_policy_inputs` round trip, `test_buildings_fire` seeded-error pin |
| to-hit | heat +1 from heat 9 instead of 8 | not run (time box; machine memory budget full most of the afternoon) |
| damage transfer | a destroyed right arm passes damage to the CT | unit: `test_breach_replay` episodes, `test_hull_breach` transfer |
| crits | a 10 gives 1 critical hit instead of 2 | unit: 56 tests in 12 files (`test_continued_turn`, `test_breach_replay`, `test_physical_replay_games`, `test_overshoot_replays` ...) |
| heat | jump heat max(3, hexes - 1) | unit: `test_java_corpus` TestSlice (heat_buildup); val: `test_val_fire_plan` Jenner plans (heatBuildup 4 vs 3); sto: missed |
| heat | **a destroyed or breached heat sink still sinks** | **one fixture only**: val `test_val_physical_exchange` `[physical_engine_heat]` (2 tests: "heat after the heat phase sim 0, Java 7"); unit 1,615 passed, sto 45 passed, the rest of val (heat, fire exchange, crit state, fire plan, combat, damage, pilot files) passed |
| piloting rolls | 20-damage roll from 22 damage | unit: `test_buildings_fire` duel replays |
| ammunition | last bin used first | not run (time box; machine memory budget full most of the afternoon) |
| movement lists | heat MP loss heat // 6 | not run (time box; machine memory budget full most of the afternoon) |
| line of sight | woods block at 4 points | not run (time box; machine memory budget full most of the afternoon) |
| physical attacks | punch damage floor(t / 10) | not run (time box; machine memory budget full most of the afternoon) |
| deployment | facing centre row rounded up | unit: no failure in the first 31 % when stopped at the time box (T-884: no JVM test tells deployment orders apart) |
| initiative order | ties not rerolled, RL moves first | unit, **sim-only tests only**: `test_policy_inputs` round-trip coverage and `test_princess_herding` wiring (a state class no longer reached); no Java comparison failed (`validate_initiative_trace` is Java-only) |

The heat-sink error is live (a Trebuchet at heat 30 with two sinks destroyed ends at 14 by the rule, 12 with the
error) and 32 of the 132 stored validation traces have a destroyed sink, yet one probe is all that holds it: the
physical-exchange replay of `physical_engine_heat`, where a kick takes the engine and sinks in the same phase.
`validate_heat_generation` (now with a sim leg) runs on five traces whose validated rounds have no lost sink; the
corpus compares `heat_capacity`, a property the error bypasses; the fire-exchange replays compare heat only after
rounds with sinks intact.

## Fixes made (tests only; no sim change)

1. `fire_plan._compare_to_hit` — a weapon-count mismatch between Java's report and the sim's fire order, and a
   weapon Java can fire that the sim calls impossible, were silent; both are now errors. Before / after on the
   validation run: 1,996 to-hit numbers compared, 0 errors, unchanged (both branches 0).
2. `test_heat.validate_heat_generation` — besides the hand formula, every validated round now runs the sim's
   own rules (`_sim_round_heat`: the unit rebuilt from the observation, `heat.apply_heat` with the report's
   movement, `heat.engine_crit_heat`, `heat.dissipate_heat`) and compares the result with Java's heat; a round
   without a sim template is an error, so the leg cannot go silent (`sim_rounds == rounds_validated`).
   Before / after: Preta 9 rounds (0 sim rounds -> 9), jump 12 (0 -> 12), stochastic heated 12, damaged 3,
   Jenner 12 (0 -> same); 0 mismatches. Over every stored trace (not part of the suite): 651 rounds, the sim
   leg and the hand formula disagree with Java on the same 49 rounds of 13 traces (fire-plan probes, `psr_bare`,
   `legged_prone`, `physical_engine_heat`: the validator's state assumptions, not the sim) and never one
   without the other. **No sim-vs-Java difference was exposed.**

## Second session: seeded errors finished, T-930 to T-933 (branch `java-only-validators`)

Git: megamek-gym `java-only-validators` from master `61e49ad`; megamek `6463b6e96d` (read-only). All numbers
measured on the stored traces of the audit (pickled, no JVM) unless marked; 2 Python workers.

### Seeded errors, all areas

The six areas not run before, the deployment rerun, and a second, subtler error per area of my own
(`tools/validation/validator_audit/seeded_errors.py`; unit = the 55 stored-record unit files, `--maxfail=1`;
every catching test below passes on the clean tree: 45 first-failing tests and the corpus, deployment and building files, 105, rerun):

| Area | Seeded error | Caught by (first failing tests) |
|---|---|---|
| to-hit | heat +1 from heat 9 instead of 8 | unit: `test_java_corpus` TestSlice (Java's to-hit descriptions) |
| to-hit (2nd) | medium range bracket ends one hex early | unit: `test_buildings_fire` duel replay, `test_overshoot_replays` |
| damage (2nd) | a rear hit on a side torso takes front armor | unit: `test_continued_turn` replay (Java's dice), `test_aimed_shots` (sim) |
| crits (2nd) | a through-armor critical in a location lost earlier in the phase | **missed by every Java comparison**: unit only the sim's own `test_damage_resolution` (a hand-built case); the 178 stored-Java replay tests (breach, overshoot, physical games, continued turn, corpus breach, buildings, crit stream) pass, val 290 passed, sto 45 passed (T-935) |
| heat (2nd) | shutdown avoided only above the target number (boundary) | unit 1,615 passed; sto: `TestHeatRollLog::test_heat_checks_shutdown` (the new sim leg); val: `TestHeatChecksAgainstSim` (7 errors). **On the base tests: missed** (val heat / combat files 5 passed, the stochastic suite 45 passed) |
| ammunition | last bin used first | unit: `test_buildings_same` floor duel, `test_buildings_fire` duel replay (Java's dice) |
| ammunition (2nd) | the heat explosion's bin chosen by the reversed key | missed everywhere (unit 1,615, val 290, sto 45 passed), and cannot be caught today: every supported unit carries one ammunition type, so the reversed key orders its bins as the true one does (an equivalent error until a unit with two types) |
| movement lists | heat MP loss heat // 6 | unit: `test_breach_replay` episodes (Java's dice), `test_policy_inputs` round trip |
| movement (2nd) | run MP rounded down | unit: `test_continued_turn`, `test_breach_replay` replays |
| PSR (2nd) | a fall's side table mirrored | unit: `test_continued_turn`, `test_breach_replay` replays |
| line of sight | woods block at 4 points | unit: `test_buildings_fire` TestLineRules (the sim's two LOS ports against each other); Java-pinned files: `test_java_corpus` TestSlice (3 states) |
| line of sight (2nd) | an intervening hex as high as the taller unit blocks (both LOS paths) | unit: `test_aimed_shots`, `test_damage_resolution` partial cover (sim's own); Java-pinned files: `test_java_corpus` TestSlice (6 states) and TestControls, `test_buildings_fire` seeded-error pin on the corpus slice |
| physical attacks | punch damage floor(t / 10) | unit: `test_princess_melee` (Java's damage per decision) |
| physical (2nd) | a kick halved for the kicking leg's actuators only | unit: `test_princess_melee` |
| deployment | facing centre row rounded up | unit: `test_policy_inputs` round trip (rerun to the end: caught, 244 s); `test_deploy_facings` 4 tests (stored Java starts; not in the audit's unit set) |
| deployment (2nd) | the high deployment roll deploys first (sign) | unit: `test_policy_inputs` round trip; `test_deploy_facings` deployment initiative |
| initiative (2nd) | the RL and opponent rolls swapped (order of two rolls) | unit: `test_continued_turn` replay, `test_hull_breach` (sim); `test_initiative_java` 4 of 4, the initiative validator 1,528 errors |
| initiative (1st, again) | ties not rerolled | now `test_initiative_java` 3 of 4 and the initiative validator (166 errors); before: sim-only tests only |
| heat (1st, again) | a destroyed or breached sink still sinks | now `TestHeatWithLostSinks` (11 rounds) besides `physical_engine_heat`; before: that probe only |

### T-930: the heat check on traces with a lost sink

The 49 rounds of 651 where the formula and the sim leg both disagreed with Java, verified one by one:

| Cause | Rounds | Check |
|---|---|---|
| fire-plan probes re-inject heat at every decision (`state_fn`: `max(0, cap + 5 - tolerance)`); the observation recorded is the post-injection one | 41 (9 probes) | Java's heat equals the injected value in 41 of 41: the round's end heat is never recorded, these rounds cannot be validated |
| heat injected after the observation (`physical_engine_heat`, `_STEP_STATE` heat 7) | 1 | the firing report's start heat 7 + engine 10 - 10 = 7 = Java |
| a prone mek's declared arm weapons Java makes impossible (`psr_bare_trebuchet` 5, `legged_prone` r4 1) | 6 | `weapons_fired_heat` is the declared plan heat; without the blocked arm: `legged_prone` r4 AC/20 7 + LA ML 3 + 3 - 11 = 2 = Java |
| the AMS's engagement heat (`exchange_preta_trebuchet_b` r7) | 1 | 0 + 15 + engine 5 + AMS 1 - 20 = 1 = Java (naive firing declares the AMS itself: already in the plan heat) |

The validator now reads these (`_prone_braced_arm_heat`, `_ams_heat`, the firing report's start heat), and the
check runs on both units (owner 1 never ran): over every stored trace only the 41 fire-plan rounds still
differ. New `TestHeatWithLostSinks` (validation): the 47 exchange / physical / water duels plus `legged_prone`,
both units, 258 rounds exact, all through the sim's rules, 64 with a sink lost, 11 where the lost sink changes
the heat; `heat_sinkhit` fails 11 of them (before: one probe). Same-round effects, all stored traces, both
units: 23 rounds with a new engine hit (19 cannot tell, 3 match Java only with the hit counted, the fourth was
the round below), 33 with a sink lost in the round, all exact.

**A sim-vs-Java difference (T-934, sim unchanged).** Running owner 1 found one round: `psr_ct3_trebuchet_gyro`,
entity 2 (Trebuchet, prone after a failed get-up, gyro destroyed), round 8, declared LA ML, RA ML, RA ML,
LA SRM 6. Java (`Compute.getProneMods` -> `isFiringFromArmAlready`) blocks an arm weapon after *any* earlier
declared weapon in the other arm, fired or not: only the LA ML fires, heat 0 + 3 + 3 + 10 - 16 = 0 = Java. The
sim (`firing.declare_fire`, "Prone arm restriction") fires every weapon of the first arm that fires: LA ML and
LA SRM, heat 4. Java also rolls 2d6 and spends ammunition for the blocked shot before its impossible check
(WeaponHandler.java:2094-2105 against :999; bin 13 -> 12), the sim neither. The validator's read follows Java;
the sim's rule is the director's `t934-prone-arms`.

### T-931: what each Java-only validator now is

| Validator(s) | Now | Where the sim's side is compared with Java |
|---|---|---|
| `validate_initiative_trace` | **sim leg**: Java's dice through `Game._roll_initiative`, the first mover and the dice drawn compared; every cached trace: 796 records, 796 replayed, 732 first movers (64: a truncated game's last report), 0 errors | itself, and `test_initiative_java.py` (488 stored records); `init_tie` 166 errors, `init_order` 1,528 |
| `validate_heat_checks_trace` | **sim leg**: each rolled target number probed through `check_overheat` / `attempt_startup` at the record's heat, the outcome on Java's roll, automatic shutdown / start-up; all cached traces: 16 records, 18 target numbers, 5 automatic, 0 errors | itself; `heat_shutdown_tn` 7 errors |
| `validate_heat_trace` / `validate_initial_heat` / `validate_shutdown_consistency` | harness check (docstring) | `validate_heat_generation`'s sim leg, `TestHeatWithLostSinks`, the exchange duels |
| `validate_psrs_trace`, `test_psr_falls` (all but `validate_no_elevation_psr`) | harness check (docstrings) | `fire_exchange` per-roll target numbers, `physical_exchange._compare_phase_psrs`, `test_breach_replay`, `test_continued_turn` (`psr_fall_side`, `psr_20dmg` caught there) |
| `validate_damage_step` / `_trace`, `validate_damage_vs_roll_log` | harness check (module docstring) | `test_continued_turn`, `test_breach_replay`, `test_overshoot_replays`, `test_physical_replay_games`, exchange duels (`dmg_rear_side`, `dmg_transfer` caught there) |
| `validate_crits_trace`, `validate_crit_step` / `_trace` | harness check (docstrings) | the stored replays and `test_crit_slot_stream` (`crit_table` caught by 56 tests); a through-armor critical in a location lost earlier in the phase has no Java case (below) |
| `validate_physical_attacks_trace` | harness check (docstring) | `test_princess_melee::test_damage_and_threat_arc` per decision (`phys_punch`, `phys_kick_leg` caught there), `test_physical_replay_games` |
| `validate_weapon_heat_vs_roll_log` | unchanged (T-932) | `validate_heat_generation` |

### T-932: why the roll-log checks cannot be made exact from the records

Java's roll log records weapon attacks that hit only: a miss returns at WeaponHandler.java:1136-1139, before
`RollLog.recordWeaponAttack` (:1182); 728 of 728 sampled records are hits. So the weapon-heat check can never see
a whole round. The damage check fails on whole steps too: of 394 steps whose damage the roll log should
account for alone (no physical hit, fall, explosion, destroyed location), 163 differ, e.g. `boundary_hill_left`
step 2, 9 damage logged to the right leg of a mek in partial cover, its armor unchanged: hits absorbed by cover
are logged as hits. Both need a bridge change (log misses and cover absorption), so T-932 is rewritten as that;
the sim's damage is compared exactly by the replays meanwhile.

### Tests changed (counts measured)

| Test | Before | After |
|---|---|---|
| `test_val_combat::TestRollLog::test_roll_log_initiative` | 10 pairs checked against Java (roll_log trace) | roll_log 7 records, 7 replayed through `Game._roll_initiative`, 7 first movers; melee 10 / 10 / 10 |
| `test_initiative_java.py` (new, 4 tests) | — | 488 stored Java records replayed, 441 first movers (sprint 358 / 330, building fire 79 / 70, building same 50 / 40, round end 1 / 1) |
| `test_val_heat::TestHeatRollLog::test_heat_checks_shutdown` (stochastic) | 1 record, Java-only | 1 record, 1 target number through `check_overheat` |
| `test_val_heat::TestHeatChecksAgainstSim` (new, validation) | — | 5 traces: 9 records, 9 target numbers + 5 automatic outcomes |
| `test_val_heat::TestHeatWithLostSinks` (new, validation) | — | 47 traces, both units: 258 rounds, 64 with a sink lost, 11 where it binds |
| `validate_heat_generation` in the existing heat tests | passed | passed (reads fixed: start heat, blocked prone arm, AMS) |

## Move identification after a fall (third session, branch `replay-move-id-audit`)

The street-move replay picked Java's move by Java's facing after it, which a fall at the end hex turns
(new facing = facing + d6 - 1, the same die choosing the hit side; `2026-12-17-t950-standup-roof.md` "Falls at the
end hex"). Audited: every test, validator and tool that names Java's executed move (or another Java choice)
from the state after it. Candidates: the **248** decisions of the raw corpus (`runs/java_corpus/6463b6e96d/raw`)
that end with the mover's failed run-with-damage (103), landing (39) or jump-into-water (106) roll, 200 of them not
on the front. Counts measured on the branch's tree; no JVM.

| Harness | How it identifies the move | Of the 248 | Verdict |
|---|---|---|---|
| `test_buildings_inside.inside_move` (`test_street_moves_java`, Downtown) | end hex, facing, prone, MP while the round lasts; a fall: hex, a facing whose turn gives Java's side, the move making the roll | 11: 8 replayed exact (`FALL_MOVES`), 3 pinned skips (weapon fire 2, continued turn 1) | fixed by t950; now on the shared helper |
| `breach_replay.own_move` (`test_breach_replay`, `test_round_end`) | Java's list: end hex, facing, prone, MP / hexes from the firing report or the next observation; a fall in place: the side rule | 182 move episodes (all exact); 66 in pinned skip buckets (weapon fire 30, unit gone or game over 30, explosion 4, wake-up 2) | fine; side rule moved to the helper, seeded control added |
| `building_states.identify_skid_move` | skid checks' targets in order, skid line through the charged hex, side from the step's facing, Java's hexes moved | 0 (skid falls, not end-of-move) | fine; helper |
| `legal_list_states` `prone_jump_exec` (`test_legal_list_fixes`) | end hex and MP = hexes + get-up; facing only when Java's unit ends standing | 2 (landing falls; any jump to the hex is replayed) | fine for what it compares (targets, hex, MP, prone); the fall's side is not stored |
| `prone_water_exec`, `test_val_get_up`, `test_continued_turn` | not identified (a move of the class) / the scripted action | 0 | fine |
| `test_round_end` draw replay | `own_move` for the get-ups; the skid: the only legal move whose replay fits, pinned to index 116 | 0 | fine |
| `test_princess_behavior` (manual, `validate_sim.py`) | Princess's (hex, facing) after the move from `prev_round_enemy_*` | not on the corpus | measurement only, no assertion: a fallen Princess reads as a facing miss (T-981) |
| `princess_tie_states.attach` (games mode) | her logged decision lines matched by (hex, facing) after the move | not on the corpus | no fixture since 2026-12-16; a fall drops or shifts a rank line (T-981) |
| `decision_state`, `skid_states`, `skid_unit_states`, `sprint_states`, checkpoint parity, Princess path / hazard / sprint / physical / melee states | the recorded action (`action_taken`) or Princess's dumped path | none | fine |

**Shared helper.** `tests/sim_validation/java_falls.py` (`FALL_SIDES`, `SIDE_OFFSET`, `fall_side`, `facing_fits`,
`side_after`, `makes_end_roll`) replaces four copies (`test_buildings_inside`, `breach_replay` with its dice,
`building_states`, `test_val_get_up`). Rebuilt from the raw corpus, `breach_episodes.json.gz` and
`building_states.json.gz` are identical to the stored fixtures. **Seeded control**
(`test_breach_replay::TestMoveReplay::test_move_facing_before_the_fall`): the 185 fall-in-place move episodes
replayed with the move's facing set to Java's facing after the fall. All 150 falls on a side other than the
front then differ, and the 35 front falls are the same move. The street replay's control is
`test_fall_does_not_turn` (t950). No real sim-vs-Java difference was found, so no known list was needed.

**Recording the move.** The corpus collectors choose the action in Python (`java_corpus.py`: `action_fn`,
`outcome_parity` lanes), and the live traces carry `action_taken`, but the raw corpus stores only observations.
Storing the index (and Java's path) per decision needs no bridge change, and Princess's executed path is already in
the `rl.debug.paths` dump: T-980.

## Conclusion

The `47cbda1` blind spot was the only check comparing nothing. The larger gap is structural: about a third
of the trace validators (21) are Java-only consistency checks, and the heat rules were compared with Java only
through Java-side arithmetic. Every seeded error that was run (8 of 14) was caught, mostly by the stored-record replays rather than
by the live validators; the thinnest are the destroyed-sink error, held by a single probe, and the initiative
tie, caught only by sim-only coverage tests because the initiative validator reads Java alone. Six areas
(to-hit heat term, ammunition, movement heat MP, line of sight, punch damage, deployment facing) were not run
in the time box; the switchboard in the scratch worktree runs them in ~5-12 min each.

Second session: every rule area has now had two seeded errors. Of the 25, 23 are caught by a test that compares
with Java; two of those (the initiative tie, the shutdown boundary) only by the new sim legs of this branch. Of the
other two, a through-armor critical in a location lost that phase is held only by a sim unit test (T-935). An
ammunition-explosion bin key cannot be caught, because it is equivalent for every unit carried today.
Initiative and heat checks now replay the sim on Java's dice, and so does the heat check with lost sinks on
both units. The other Java-only validators say in their docstrings which replay holds their rule. Running the
heat check for owner 1 found the one real difference: which arm weapons a prone mek may fire (T-934).


## Next steps

1. T-934 (director's `t934-prone-arms`): the sim's prone arm rule as Java's, with a stored-record test of the fired set.
2. T-935: one Java case of a through-armor critical in a location lost that phase.
3. T-932: the bridge logs misses and cover absorption; then the two roll-log checks become exact.
4. Rerun `tools/validation/validator_audit/` counts when a validator is added.
