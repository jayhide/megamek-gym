# T-208 re-collection P4: building fire, sprint, Princess melee and physical sets

> **Bottom line** — *T-208 P4: fire / melee / physical sets on the merged Java* · kind `validation` · verdict `measured`
> **Q:** Do the building fire, sprint, Princess melee and physical replays still hold once their stored Java sets come from the merged upstream Java?
> **A:** Yes: 7 sets re-collected on megamek 6463b6e96d, no pre_merge left; three sim rules ported (T-213, T-660, T-661), so all exact but 8 Princess pushes (T-170). 15 game_hash games moved (dice order).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `recollect-p4` (base `ad08005`), the rule fixes on `fix-p4-rules` (`7341fb8`), integrated on `integ-1216d`; megamek `6463b6e96d` (read-only)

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
Every comparison is exact. The re-collection first left four classes of mismatch; three were sim rules, ported on
`fix-p4-rules` (next section). What remains is pinned to its exact count and owner:

| Owner | Set | Pinned |
|---|---|---|
| T-170 | princess melee | Princess chooses a push on 8 decisions (4 plain, 4 `hip`). Pushes are not ported (`test_princess_melee.CHOICE_KNOWN`) |

Closed by the ports: T-213 (66 melee choices), T-661 (3 physical games, now the `unconscious-avoid` seeded control),
T-660 (1 sprint move). T-663 (no stored game reaches the engine-slot rule) is closed by a live fixture,
`physical_engine_slots` in `test_val_physical_exchange` (two engine hits and the gyro injected on the server's copy,
a coverage floor, the seeded control `engine_slots_closed_at_three`); the stored set's control stays pinned to no game.

## Sim rules changed (`fix-p4-rules`)

| Rule | Java | Sim change | Behaviour that moves |
|---|---|---|---|
| T-213 | Princess scores her physical attacks on the location table of the units' absolute levels, `Entity.getElevation()` + hex level (PhysicalCalculator.java:448-467, 505-516) | `melee._scoring_tables`, for `physical_options` and `building_attack_options` (was elevations above the hex surfaces) | Princess's kick / punch choice wherever the two differ: adjacent hexes one level apart (hills, pits, buildings). With it the expected-damage reward's `opp_melee_expected` term (her chosen attack, `game_combat`) and the RL unit's choice under `rl_physical: princess`. The table an attack resolves on is unchanged |
| T-660 | a fall without a roll of its own during the unit's move takes `getBasePilotingRoll()`, which reads `Entity.moved`: the pre-move type until the move ends (MovePathHandler.java:1116, 1279) | `Unit.moved_before_move` set around `_execute_move`; `crew.fall_avoid_target` reads `Unit.java_moved()` for a rollless fall | a basement fall during a sprint's skid avoids pilot damage at 5, not 7 (no +2 "Sprinting") |
| T-661 | an unconscious pilot's roll to avoid a fall's pilot damage is an automatic failure, checked when the roll is made (TWGameManager.java:25309-25312) | `crew.avoid_target_now` in `pilot_avoid_fall_damage`, every fall of the sim | an unconscious pilot falling takes the hit without a roll, so the two dice it used to draw are not drawn: **dice order shifts for the rest of the game** in ordinary games, not only the 3 stored ones |

Latent edge left: a basement fall in a sprint's further turn after a failed get-up (Java's `moved` is then the first
turn's type, the sim's `moved_before_move` spans both turns): TODO.md T-671.

### Game-log hashes

`tools/validation/game_hash.py check` on the merged tree: 12 of 320 default games and 3 of 88 long games changed
(locust_desert 1000, locust_grass 1004 / 1006, jenner_grass 1006, jenner_woodland 1007, preta_downtown 1006,
preta_woodland 1000, treb_grass 1007, hbk_woodland 1007, jenner_bf2_jumpaction 1000, jenner_downtown_sprint 1006,
preta_woodland_reply 1000; locust_bf2_long 1001, hbk_downtown_long 1003 / 1004). Attribution by undoing each rule
in the moved games: with all three undone every game is back on the old digest (nothing else moved); with T-661 alone
undone, all 15 are back; with T-213 alone undone, none. Each moved game has exactly one unconscious-pilot fall where
the rule changes the target (5-10 → automatic failure); the T-213 table differences logged in 6 of them fall after
the divergence. T-213 and T-660 move no reference game. Both references re-recorded on `integ-1216d` (sim
`14e5c70`), compiled and pure-Python pathfinder forms identical.

Two more seeded pins of the unit suite moved, each back with the rules undone: `test_reply_equivalence`
`downtown-sprint` (93 → 94 decisions; back only with T-660 and T-661 both undone), re-recorded with its own
`--record` (no other cell changed); `test_terminal_reward` `urbie-heat-74` (T-661: the game no longer ends in the
heat phase), rescanned as its comment prescribes: no UrbanMech heat ending in seeds 0-1000, 1295 is the first.

### Parity gate

`outcome_parity.py gate --workers 4` on `integ-1216d` (`8d4e1c1`, 61 cells, 25,000 sim games, 694 s) flags 12 groups,
the same 12 with the same verdicts as on `fix-p4-rules` and on its base `ad08005` (the review's runs):

- BRANCH (6): Princess City (Downtown) Locust, Preta, Trebuchet, UrbanMech; Princess Woodland Preta, UrbanMech.
- MOVED (6): dual Jenner BattleForce 2; Princess Downtown Hunchback; Princess Jenner BattleForce 2 `park3-13`; Princess
  Jenner Woodland `park6-5`; Princess Trebuchet Woodland; Princess UrbanMech BattleForce 2.

Cause of all 12: TODO.md T-581, the accepted table's cells are old-Java references while the sim carries the Princess
ports and the divided-line fire rule (dual Jenner BattleForce 2: the T-212 / T-340 ports); not re-recorded here. This
branch's rules move no group: against the branch and base runs every gap is within 0.2 points except Princess
Downtown Jenner (1.3, `ok`), Downtown UrbanMech (0.7), Locust (0.4) and Trebuchet (0.2), the Downtown / Jenner cells
master's roof-step port (T-640 / T-641, merged since `ad08005`) moves.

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
  - The stream explosions now carry Java's terminal state, so there are 0 records-only.
- **Cluster table.** `test_cluster_table_java` reads 56 missile records: 51 SRM 6 from the re-collected sets (the
  earlier 45 included 3 SRM 4, which the new sets lack) and 5 SRM 4 from a new small set,
  `tools/validation/cluster_states.py` → `tests/data/cluster_states.json.gz`, with a floor of one record per rack
  size a supported unit carries.

### Coverage lost in the re-collection

Floors were met everywhere, but these classes have fewer or no stored cases now:

- Building fire: "blocks the shot" 15 → 5 and hit table "4" 19 → 6 (both at their floors), partial cover 70 → 32.
- Physical stream: right punches 10 → 5, kicks 14 → 4.
- The stored Hunchback chained two-bin explosion (`physical_preta_hunchback_2` round 12) is gone; the record order
  of a two-bin chain is checked on constructed records only (`test_physical_replay_games::test_chain_explosion_nests`).
- The nested-search case `w4_g10_s1` (a roll before a fall's explosion and the explosion's own rolls, the old set's
  round 6) is constructed only (`_PUNCH_THEN_FALL`); no stored game of the new set is named for it.

## Not done

- Pushes (T-170), clubs (T-171): not ported.
- The stored physical set has no game for the engine-slot control (covered live instead, above).
- The parity gate's accepted table is not re-recorded (T-581).
