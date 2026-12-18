# Two validation failures on master 95d3a623: a stale pin, a rebuild gap, pilot hits past six

> **Bottom line** — *Validation fixes: prone-arm pin, blown-off leg rebuild, hits past six* · kind `validation` · verdict `ported`
> **Q:** Why did the 2026-12-18 validation suite fail `test_every_declared_shot_is_compared` and `[melee_trace]`'s pilot-roll check?
> **A:** A pin left at 2 by T-934's validator rule (Java: 3); a test rebuild missing a leg blown off that phase (sim right, T-282 / T-373); on reruns Java's 6 against the sim's 7 hits past death, now capped (T-360).

Date: 2026-12-18 · Status: concluded
Git: megamek-gym branch `val-fix-1218` on master `95d3a623`; megamek `/home/jhyde/projects/megamek` (read-only, not compiled)

## The failures

Validation suite on master `95d3a623` (no `--rng-seed`, 918 s): 2 failed, 362 passed.

| Test | Deterministic? | Cause | Introduced by |
|---|---|---|---|
| `test_val_fire_exchange::TestFireExchange::test_every_declared_shot_is_compared` | yes: a dual-bot duel on a pinned seed; 3 on every rerun without `--rng-seed` | stale pin | `t934-prone-arms` (c1d8bb53) |
| `test_val_pilot::TestCrewRollRecords::test_every_pilot_roll_follows_the_sim_rule[melee_trace]` | no: a real-Princess game (her ties break on JVM identity hashes), different on every run, `--rng-seed` included | two rare events the test had met before (T-282 / T-373, T-360) | none (test rebuild gap; sim rule gap since the pilot-damage port) |

## 1. `declared_impossible` 3, pinned 2

`psr_ct3_trebuchet_gyro` (seed 2): the prone Trebuchet (entity 2) declares in its round-8 plan LA Medium Laser,
RA Medium Laser, RA Medium Laser, LA SRM 6 (Java's `fire_plan`, read from the trace). Java's rule
(`Compute.getProneMods` -> `isFiringFromArmAlready`, Compute.java:2582-2586, 2611-2631) walks every earlier
declared attack of the unit, fired or not: both right lasers (the left laser came first) and the left SRM 6 (the
right lasers came before it) are impossible, 3. The validator's `java_declared` copied the sim's old first-arm
rule (the SRM 6 fired: 2) until c1d8bb53 (T-934) moved it to Java's; the pin and its comment were not updated
because the T-934 branch did not run the validation suite. Java's record of the phase: heat 0 against the old
rule's 4 (the T-934 entry), no Java hit from any of the three. The replay of the phase is exact (0 errors) with
the sim declaring Java's way. Re-pinned to 3 with the reason in the comment.

Under `--rng-seed` the duel seeds change (`conftest`: `rng_seed * 100 + k`) and the pin fails (seeds 1, 2, 3: 0
impossible); it did so on master as well: T-1020.

## 2. Fall-avoid target 12 against 10 (`melee_trace`)

Java's record (entity 1, round 4): Princess's kick hits the rear left leg (seq 13), the critical roll of 12 blows
it off (seq 15), the automatic "leg destroyed" roll fails (seq 16, base 5 + "Left Leg Hip Actuator destroyed" +2,
"leg destroyed" +5, "was kicked" 0), the fall roll's target is 12. `TWRulesPSR.legDamageModifiers`
(TWRulesPSR.java:104-130): a leg doomed this phase is not yet bad (`isLocationBad`), its missing hip slot is
bad, +2. The sim's rule already gives 12 (`Unit.base_piloting_target`, `blown_off_this_phase`;
`test_pilot_damage::test_leg_blown_off_this_phase_adds_its_hip`). The test rebuilt the unit from the
observation *before* the round, with both legs intact: 10. A fixture gap, as T-282 / T-373 suspected.

Fix (`tests/test_val_pilot.py`): `_apply_legs_blown_off` applies the round's `<LEG>_blown_off` critical
records before the failed roll; in the roll's phase (no phase start, the first weapon hit or the first
non-skid physical attack, between the two) as lost this phase, else as a bad leg (+5). No-JVM tests on the
record above (10 without, 12 with) and on the earlier-phase case.

## 3. Pilot hits past six (found on the reruns)

Reruns of `[melee_trace]` (`--rng-seed 1`: 2 of 4, then 1 of 8) failed elsewhere: Java's crew-damage record
`hits 3, total 6` after 4 hits (a failed ejection), the test's running count 7. `Crew.setHits` -> `setDead`
sets the hits to 6 (Crew.java:1138-1146, 1209-1215), read by `recordCrewDamage` (TWGameManager.java:19102-19103).
The sim's `crew.damage_crew` ran on to 7 (T-360, seen 2026-12-16 on `legged_prone_trace` seed 1). Fix: the
total is `min(before + damage, DEATH)`; the test expects the same; `test_pilot_damage::test_hits_past_six_are_six`
fails on the old code.

Behaviour change: only a dead crew's `pilot_hits` (and its `crew_log` total), 6 instead of 7-12. No reader acts
on it: the observation caps pilot hits at 1 (6 / 6), Princess's morale and `is_crippled` read a live unit.
Measured:

- `game_hash.py check`: 6 of 320 (`game_hashes.json`) and 2 of 88 (`game_hashes_long.json`) games differ, steps
  and enumerations unchanged; a scan of all 408 games with `damage_crew` instrumented flags exactly these 8 (5
  ejections, 3 ammunition explosions, each past 6). References not re-recorded.
- `behaviour_diff.py --base master` (absolute `--megamek-dir`; a relative one leaves 894 of 1,083 states
  unrepresentable and passes, T-1022): `step` family only, 3 states, every difference `crit_state.pilot_hits`
  8 / 9 -> 6; `obs`, `reward`, `moves`, `princess`, `fire`, `physical`, `psr` 0 changed.
- `outcome_parity.py gate --workers 4` (67 cells, 33,600 sim games): "no group moved", every cell (move) +0.0; KNOWN as before (dual Locust BF2, T-1001).

## Which test should have caught them

- (1) The T-934 branch's checklist: the validation suite (it pins the count it changed) was not run before the
  merge.
- (2) and (3) are rare in a game that changes every run; T-282 / T-373 / T-360 already named them. A no-JVM
  test of the validator's rebuild on a stored record (added) and of the sim's cap (added) catch them now.
  Remaining rebuild gap of the same kind (earlier-phase leg / slot damage in the round): T-1021.
