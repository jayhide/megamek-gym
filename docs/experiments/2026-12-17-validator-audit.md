# Validator audit: which sim-vs-Java checks compare nothing, or much less than their names claim

> **Bottom line** — *Validator audit: blind checks and seeded sim errors* · kind `validation` · verdict `measured`
> **Q:** Which checks of the sim-vs-Java suite pass while comparing nothing, and which seeded sim errors does the whole suite miss?
> **A:** No other check compares zero items; 21 trace validators check Java only with Java. 8 of 14 seeded errors run, all caught; a sink-hit error by one probe, a tie error by sim-only tests. Heat check given a sim leg.

Date: 2026-12-17 · Status: concluded (time-boxed, ~4 h; seeded-error coverage partial, below)
Git: megamek-gym `validator-audit` from `t802-falls` `47cbda1`; megamek `6463b6e96d` (read-only)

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
suite on the stored traces (own-JVM files left out unless named), sto = the stochastic suite on its seed-1 traces.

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

## Conclusion

The `47cbda1` blind spot was the only check comparing nothing. The larger gap is structural: about a third
of the trace validators (21) are Java-only consistency checks, and the heat rules were compared with Java only
through Java-side arithmetic. Every seeded error that was run (8 of 14) was caught, mostly by the stored-record replays rather than
by the live validators; the thinnest are the destroyed-sink error, held by a single probe, and the initiative
tie, caught only by sim-only coverage tests because the initiative validator reads Java alone. Six areas
(to-hit heat term, ammunition, movement heat MP, line of sight, punch damage, deployment facing) were not run
in the time box; the switchboard in the scratch worktree runs them in ~5-12 min each.

## Next steps

Ranked by how likely the gap hides a sim error that matters in training (TODO lines):

1. T-930: run the sim's heat dissipation against Java on rounds with a lost sink (the seeded error above).
2. T-931: give the Java-only PSR / fall, initiative and damage-step validators a sim leg, or rename them as
   harness checks.
3. T-932: `validate_weapon_heat_vs_roll_log` is one-sided and thin; `validate_damage_vs_roll_log` compares 5 of 20
   attacks.
4. T-933: keep the audit's counting plugin and seeded-error switchboard as a tool, so a new validator's
   counts are checked once.
