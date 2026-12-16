# T-208 re-collection P4: building fire, sprint, Princess melee and physical sets

> **Bottom line** — *T-208 P4: fire / melee / physical sets on the merged Java* · kind `validation` · verdict `measured`
> **Q:** Do the building fire, sprint, Princess melee and physical replays still hold once their stored Java sets come from the merged upstream Java?
> **A:** Re-collected all 7 sets on megamek 6463b6e96d, no pre_merge left. Exact but for pinned cases: T-213 66 + T-170 8 melee choices, T-661 3 physical games, T-660 1 sprint move. Engine-slot control has no game (T-663).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `recollect-p4` (base `ad08005`), megamek `6463b6e96d` (read-only)

## What was re-collected

T-208's package P4. Every set comes from megamek `main` `6463b6e96d` (upstream `1ead294a6b` merged with the RL
bridge, Total Warfare pinned). Raw collections and logs are in
`runs/recollect-p4-6463b6e96d/`, with the driver scripts `chain.sh`, `chain2.sh` and `chain3.sh`. Ports were leased
(`workstation.lease_port_blocks`), at most 4 JVMs ran at once, and every collection ran as a `ws.py` tool job.
Wall time was 32 min in total, so at most about 2.1 JVM-hours.

| Set (`tests/data`) | Collected | Wall (4 lanes) | Tests |
|---|---|---|---|
| `building_fire_states` | 15 dual-bot hold duels: the 7 B4 fixtures, the new `same_building_above` (one level apart in one building), and 7 more dice seeds of the 3 duels the new dice end in round 2 (`BUILDING_FIRE_SEEDS`). Also 8 real-Princess building-attack games | 85 s | test_buildings_fire, test_cluster_table_java, test_overshoot_replays (fire) |
| `building_same_attack_states` | 25 records (20 quiet) | 28 s | test_buildings_same, test_cluster_table_java |
| `sprint_states` | 411 sprints (dual-bot, `tacopsSprint`) and the melee games against the real Princess | 288 s | test_sprint_java, test_sprint (docstring), test_cluster_table_java |
| `princess_melee_states` | 508 decisions from 30 Woodland mirror games per unit. Also 108 decisions from 8 games per unit and per variant with Princess's unit in an injected state (`--variant hip` and `hip_no_left_arm`: weaponless, a hip hit, the left arm gone) | 1011 s | test_princess_melee (and test_val_melee_rules imports its reconstruction) |
| `physical_trebuchet_jenner_games` | 211 real-Princess games (`tools/validation/physical_games.py`, seeds `101 + k`) | 463 s | test_physical_replay_games, test_overshoot_replays (physical) |
| `physical_stream_games` | the 8 stream games | 18 s | test_physical_stream, test_physical_replay_games (explosions) |
| `damage_timing_obs_probe.txt` | probe re-run | — | byte-identical; docstring note only |

The real-Princess collectors go through `collect_game_trace`, which hardcodes `auto_wake_pilot=True`
(`tests/sim_validation/collector.py`). That setting was kept, because T-361 is an open user decision. Princess's
physical choice and her per-path physical terms do not read her posture, so no `[rl-rank-posture]` capture was
needed.

## What the tests compare now

No test reads `pre_merge` any more. Removed: `test_buildings_fire`'s `OLD_JAVA_RULE_DUELS` and its control,
`test_buildings_same`'s pre-merge autouse fixture, and `test_princess_melee`'s `OLD_JAVA_RULES` and old-rule control.
The breach part of `test_overshoot_replays` is corpus-derived and keeps `pre_merge_rules(cover=False)` (T-350).
Every comparison is exact. Where a mismatch remains, it is pinned to its exact count and owner:

| Owner | Set | Pinned |
|---|---|---|
| T-213 | princess melee | 66 of 616 choices score on a different location table. The merged Java scores on absolute levels (`elevation + hex level`, PhysicalCalculator.java:448-454); the sim scores on elevations. The test checks that each of the 66 is such a decision. Scoring the sim at absolute levels (a test-side patch) leaves only the 4 plain pushes |
| T-170 | princess melee | Princess chooses a push on 8 decisions (4 plain, 4 `hip`). Pushes are not ported |
| T-661 (new) | physical treb | 3 games (g11_s112, g27_s128, g61_s162). The pilot went unconscious earlier in the phase. At the end-of-phase fall, Java's roll to avoid pilot damage is an automatic failure; the sim's is a target number (10 / 12) |
| T-660 (new) | sprint | 1 move, Downtown:Locust:3:6: a basement fall in a skid. The sim's avoid roll is 7 because it includes this move's +2 "Sprinting"; Java's is 5 |

## Coverage before → after

- **Building fire.**
  - Absorptions 63 → 149, against a floor of 40.
  - "Blocks the shot" 15 → 5, floor 5.
  - Hit table "4" 19 → 6, floor 4.
  - Partial-cover table 70 → 32, floor 20.
  - All floors are met with more seeds and the one-level-apart duel; none was lowered.
  - Under the merged rules, the same-floor duels take the normal table, and the ground floor of a tall building has
    no cover. That is why the new duel and seeds were needed.
  - Declared totals (112, 25, 8, 100) → (255, 36, 0, 241).
- **Sprint.** 367 → 411 moves. Sprint melee TN pins 59 → 69 attacks. Princess's own sprint paths are now compared
  (72 paths, exact).
- **Princess melee.**
  - Every attack is chosen at least once except the right kick.
  - The right kick cannot be chosen under the merged rules: both legs' actuators count for either kick, no unit here
    has a leg weapon, and Java takes the left kick on a tie. The sim agrees on all of these decisions.
  - Both punches (25) and the right punch alone (60) come from the injected states.
  - The punch minimum of 1 is now pinned on the merged Java's own Locust decisions, which closes T-209.
- **Physical treb.**
  - 61 → 211 games. Explosions 8 → 35, blown-off limbs 9 → 19, falls 72 → 247.
  - Every seeded control has games except the engine-slot rule, which no game reaches (T-663). It needs an injected
    state with a scripted 12; that was not run.
- **Physical stream.**
  - Left-punch phases placed under Java's order 19 → 30. The one-roll control places 11 of them, chance level
    (2e-15).
  - Right punches 10 → 5, kicks 14 → 4.
  - The stream explosions now carry Java's terminal state, so there are 0 records-only; the old two-bin chain is gone.
  - `test_cluster_table_java` now has 51 missile records, all SRM 6; the earlier 45 included 3 SRM 4.

## Not done

- No injected-state game for the engine-slot control (T-663).
- The fixes themselves (T-213, T-170, T-660, T-661) are out of scope: no sim code was changed.
