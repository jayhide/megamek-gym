# Seeded live fixtures re-pinned on the new Java's dice (T-280, T-285)

> **Bottom line** — *Seeded live fixtures re-pinned on the new Java's dice* · kind `validation` · verdict `measured`
> **Q:** Which of the 32 seeded live validation failures on the new Java are lost coverage, which fixture logic, and which real sim-vs-Java differences?
> **A:** 23 re-pinned (seed scans of up to 400 games), 3 fixture fixes, 1 real difference (T-431), 5 floors no seed meets (T-432, T-434, T-435). Found on the way: T-430, T-433, T-436.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `repin-seeds-t280` off `port-firectl` `bff845e`; megamek: the `port-firectl` session's build (upstream `1ead294a6b` + bridge + `rl-firectl-dump`), read only

## Hypothesis

Upstream `de6785ff1d` rolls initiative once a round, so the same seed gives a different dice stream
([sync](2026-12-16-upstream-sync.md), cause A). A pinned-seed fixture then misses the event it was
pinned for. Expected: most failures are coverage, fixed by a new seed under the same assertions. A
few are fixture logic that only the old dice never reached (T-285), and a few are real differences
that the new games happen to reach.

## Setup

- Fresh run of the seeded live files on the base: 32 failures in seven files.
- Seed scans with `traces/` pickles: each conftest task played at seeds 1-40, then up to 160, 200
  or 400 where none met the test, 4 JVMs under `ws.py`. Each candidate was checked with the
  tests' own assertions on the pickled trace, then the touched file was run live.
- Dual-bot fixtures replay exactly per seed. For the single-bot Princess fixtures, the whole
  bounded sequence was played 3 times.
- Rules: the same assertions under a new seed. A floor no seed meets in about 200 games is
  reported, not relaxed. A real difference stays failing with a `T-` line.

## Results

Kinds: **a** = coverage, re-pinned; **a\*** = re-pinned, and the test pins exact values of the game
(snapshot constants) that were updated to the new game's values in the same form; **c** = fixture
logic; **b** = real difference; **floor** = no seed in the range meets it.

| Test (failing on the base) | Kind | Old seed → new seed / id |
|---|---|---|
| `test_val_fire_exchange::TestAmmoExplosion` one-round bin | a | `exchange_one_round_bin` 7 → 24 |
| `TestAmmoExplosion` CASE + damage count | a | `exchange_preta_case` 2 → 50 |
| `TestHeadBlownOff` ×3 (both fixtures, seeded check) | a | `exchange_head_blown_off` 38 → 28, `_b` 57 → 61 |
| `TestCriticalTransfer` location without a slot | a\* | `exchange_crit_transfer_bare_locusts` 11 → 100 |
| `TestCriticalTransfer` hits to the center torso | floor | `_locust` seed 1 kept; none in 1-200: T-435 |
| `TestCriticalTransfer` no transfer in the same phase | floor | `_jenner` seed 43 kept; none in 1-200: T-435 |
| `TestHitTableBoundary[boundary_hill_right, boundary_edge_right]` | c | seed 1; knocked-out target held in place (T-285) |
| `TestHitTableBoundary[boundary_open]` | a | 1 → 2 (`BOUNDARY_SEEDS`) |
| `TestPilotingRolls::test_coverage` "base: Gyro damaged" | floor | `psr_ct3_trebuchet_c` 6 kept; none in 1-160: T-435 |
| `TestFireExchange::test_every_declared_shot_is_compared` | floor | 407 floor: 374 before, 349 after: T-434 |
| `test_val_crit_state::test_trace[preta_case]`, `TestCaseUnitDoesNotEject` | a + c | 4 → 2; pilot state set at each explosion |
| `test_trace[trebuchet_torso]` | a | 2 → 1 |
| `test_trace[jenner_torso]`, `TestLocationLoss` jump jets | a | 2 → 5 |
| `test_trace[ammo_ejection]` | a | `ammo_ejection_trace` 2 → 132 |
| `test_val_template_gaps` dry bin then explosion | a | `ammo_explosion_trace` 4 → 13 |
| `test_val_template_gaps` ejection alone | a\* | 2 → 132; CT armor 16 → 18 |
| `test_val_get_up` replays `[get_up_trace]`, pilot hit | a | 3 → 54 |
| `test_val_get_up` replay `[water_fall_trace]` | a | 1 → 54 |
| `test_val_leg_loss::test_damage_roll_target` | a | `legged_prone_trace` 1 → 4 (seed 1 shows T-360) |
| `test_val_pilot::TestCrewRollRecords[water_fall_trace]` | a | 1 → 54 |
| `TestCrewRollRecords[legged_prone_trace]` | a + c | 1 → 4; dead pilot is not unconscious |
| `TestCrewRollRecords[get_up_trace]` | floor | 3 → 54; ("damage", "head") in none of 1-200: T-432 |
| `TestUnconsciousPrincess` | a + c | sequence from 8 → from 21; needs the RL unit first |
| `TestUnconsciousRlUnit` | b | default sequence kept; to-hit below 2: T-431 |
| `TestAimDecisions[pilot_ko_princess_trace]` | c | the RL unit's id on the terminal observation (was T-284) |
| `test_continued_turn::test_live_java_games_are_the_fixture` | a\* | stored 49, 53, 79, 110 → 30, 33, 134, 190 |

Counts: a 23 (a\* 3 of them), c 3, b 1, floor 5 (32 in all).

### Fixture logic fixed (c)

- `fire_exchange`: a target whose pilot is knocked out and not shut down is held in place. The
  script used to turn it (T-285). An ejected pilot (a unit with no `crit_state`) is left out of the
  duel's units (`exchange_one_round_bin` seed 33, `psr_ct3_trebuchet_c` seed 1).
- `test_crit_state`: the pilot's hits and consciousness are set from Java's records at each
  explosion. Seed 4's head hit in the same phase used to read as a crit-trace mismatch.
- `test_val_pilot`:
  - The crew walker takes a dead pilot as not unconscious. Java's ejection roll after the
    explosion that kills him has no +3.
  - The KO tests read the last observation's `final_units`: most new games end while a pilot is
    out.
  - `validate_aim_decisions` takes the RL unit's id from the firing report. On the terminal
    observation `active_entity_id` is -1, so the RL unit's hits used to read as hers: that was
    T-284.
- `coverage.pilot_ko_princess`: new need "the RL unit moves first in round 1". The injection lands
  in round 1, so she must be out before her first move.

### Single-bot fixtures, three runs each (measured)

- `pilot_ko_princess_trace`, sequence from 21: seed 21 met the floor and passed all three times.
- `pilot_ko_rl_trace`: the sequence from 3 (tried first) did not repeat.
  - Run 1: seed 3 had no wake-up, seed 4 passed.
  - Run 2: seed 3 met the floor and failed on T-431 (to-hit -2).
  - Run 3: seed 3 passed.
  - Seed 1 meets the floor and shows T-431 too, so the default sequence stays. Moving the start
    would only dodge a real difference. The test fails on T-431.

### Real differences (b) and other findings

- **T-431** (pinned fixture): Java reports a to-hit of 0 or -2. The sim returns `max(2, tn)`.
- **T-430** (scan, `trebuchet_torso_trace` seed 10): the sinks of a blown-off limb still
  dissipate in Java.
- **T-433** (scan, continued-turn seed 206): Java logs a wake-up record right after a failed
  consciousness roll mid-move. The sim's replay has none.
- **T-436** (scan): ammunition counts one off, and a sim-only declared shot, in three fire-exchange
  games.
- T-360 is still real at `legged_prone_trace` seed 1. The fixture moved to seed 4 for its own
  assertions, not to avoid it: seed 1 failed `test_damage_roll_target`'s coverage first.

## Conclusion

The hypothesis holds: 23 of 32 failures were lost coverage and 3 were fixture logic. 1 is a real
difference in a pinned game (T-431). 5 are floors the new dice do not reach in 160-400 games. Those
need injected state, not seeds (T-432, T-434, T-435). Three re-pins change a test's snapshot
constants (a\*). Their form is unchanged, and they are flagged for review. Tests still failing in
the touched files:
- `test_val_fire_exchange`: declared shots, 2 crit transfers, PSR coverage (T-434, T-435).
- `test_val_pilot`: `TestCrewRollRecords[get_up_trace]` (T-432); `[melee_trace]`, a real-Princess
  game (T-282 / T-373); `TestUnconsciousRlUnit` when its sequence lands on T-431.

### Full validation suite after the re-pins (measured)

`-m validation`: 340 passed, 8 failed (12 min 46 s). Each failure has an id:
- `test_val_fire_exchange`: declared shots (T-434), two crit transfers and the PSR coverage
  (T-435).
- `test_val_pilot`: `TestCrewRollRecords[get_up_trace]` (T-432) and `TestUnconsciousRlUnit`
  (T-431). `[melee_trace]` passed in this run: it is a real-Princess game (T-282 / T-373).
- Two failures in files this work did not touch:
  - `test_val_fire_plan::TestToHitNumbers[fire_plan_urbanmech]`: 6 to-hit numbers for a floor of
    10. It was under T-352 and is now T-437.
  - `test_val_ammo::TestPrincessDryBin`: a real-Princess distance. Sync cause D, attributed to the
    rank terms, T-214.

Unit suite (`-n 6`): 28 failed, 3,810 passed.
- 26 are `test_game_hash.py` (the reference mismatches the base already has).
- 1 is `test_heat_capacity[Preta]` (T-291).
- 1 is `test_pathfind_ext::test_eval_fails_at_start_when_the_compiled_form_is_expected`: its
  subprocess timed out at 300 s under load. It passed alone in 4 s.

## Next steps

1. T-431, T-430: small ports with live cases already in hand.
2. T-435 / T-432: give the rare events injected state (`inject_state` slot damage, a bare head)
   so that no fixture waits on the dice again.
3. T-434: the user decides on the declared-shot floor, or a longer fixture brings it back.
