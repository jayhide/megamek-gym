# T-208 re-collection P3: corpus slices, breach, buildings, skid, water and legal-list sets

> **Bottom line** — *T-208 P3: corpus / breach / building / skid sets on the merged Java* · kind `validation` · verdict `measured`
> **Q:** Do the corpus, breach, building, skid, water and legal-list replays hold on sets from the merged upstream Java, with no old-rule switch?
> **A:** Yes: 12 of 13 sets re-collected on megamek 6463b6e96d, no sim rule changed; pre_merge's cover / jump-water / basement switches deleted. Residues pinned as T-701 to T-705.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `recollect-p3` (on master `462e887`); megamek `6463b6e96d` (read-only)

## What was re-collected

T-208's package P3. Every set comes from megamek `main` `6463b6e96d` (upstream `1ead294a6b` merged with the RL
bridge, Total Warfare pinned). Raw games are under `runs/java_corpus/6463b6e96d/`; logs, compare pickles and the driver
scripts (`chain1.sh`..`chain4.sh`) are in `runs/recollect-p3-6463b6e96d/`. At most 2 JVMs ran at once. Collected:
856 played corpus games (`collect --cells ac10` 160, `skid` 36, `topup` 660), 8 water duels (new `collect --cells water`),
the BattleForce 2 / Downtown probes (new `probe --board`), 2,660 inside probes and 280 skid-into-unit games.

| Set (`tests/data`) | Old source | Now | Differences, after classification |
|---|---|---|---|
| `building_states` | 4df46c5cb8 | 357 inside decisions, 51 skids | all exact; 1 skid on past a collapse (T-701) |
| `water_los_states` | ce1c938d5f | 1,451 hex pairs (929) | all exact; the water's own +1 compared apart (T-210) |
| `skid_states` | old | 452 runs, 643 checks | all exact; skids into the unit moved to `skid_unit_states` |
| `breach_episodes` | 4df46c5cb8 | 1,710 episodes, 458 games | all exact but 1 move (T-702) |
| `java_corpus_states` / `expected` | ce1c938d5f | 2,208 states | every residual in a known mechanism; F-plan 16 unverified (T-703) |
| `java_corpus_breach_states` | 4df46c5cb8 | 715 fire + 587 unit states | F-breach 819 without the rule, 3 with it (stale-input heat) |
| `building_probe_states` | 4df46c5cb8 | 2,660 probes | all exact (other unit now at (1, 15)) |
| `java_elevation_states` | 4df46c5cb8 | 875 games, 101,096 states | exact wherever a move places a unit |
| `java_corpus_building_states` | 4df46c5cb8 | 42 states | rubble paths (T-009); 8 M-building + 1 M-superset in `topup/downtown_treb_treb_s0_0` obs 24, unverified |
| `legal_list_states` | ce1c938d5f | prone jump 674, gyro 176, water 102, structure 673, bridge 1,080 | every list rule exact |
| `skid_unit_states` | old | 172 skids into a unit (280 games) | 169 exact; 3 do not finish on Java's dice (T-705) |
| `rl_list_legality` | judge `783cfe9350` | not re-collected | `RLPathJudge` is not on `main` (T-704) |

The full compare of the new corpus showed no broad disagreement: every residual class is one of `corpus.MECHANISMS`.

## Harness changes (tests and tools only)

No sim rule changed, so no game hash moved and no behaviour change. The harness now reads the merged Java's records:
the trigger "jumping into depth N water" (a flat 0 target), "landing with damaged leg or gyro", dice-less crew records
(roll -1), an infantry-only basement fall that rolls nothing (BuildingCollapseHandler.java:308-311), a doomed location
(internal -2) not yet `isLocationBad` in Java's counts (Entity.java:4792: U-doomed; in the breach replay's end comparison, below), like weapons of one location compared as a count, and breached sinks placed by Java's slot table.
`java_corpus.py` gained `collect --cells water` and `probe --board`; `skid_states.py` a `skid_unit` field. The merged Java lists an ejected MechWarrior as its own off-board unit (chassis "Pilot", one corpus state): readers that rebuild every unit skip it. Other readers of the corpus slice re-pinned: `test_armor_overshoot` (1,434 / 146), `test_buildings_fire`'s legacy-heights control (10 -> 40).

## Switches

`tests/sim_validation/pre_merge.py`: `cover`, `jump_water` and `basement` deleted (no user left). Left (T-350):
`fire_control`, `closing`, `physical`, `hold`, `water` (passive starts' defaults, the kick functions of
`test_princess_physical`), `unmoved`, `posture`, `bsteps`, `longrange`, `pre_tie_port` (passive starts, out of scope),
`hot_spot`, `sprint_penalty` (no user). The old-rule seeded controls stay as controls (`OLD_RULE_STATES`).

## Coverage lost

- `skid_states`: no skid into water ending in a centre-torso breach (2 before; the branch stays covered by rule tests); `test_skid`'s "exact: terrain" moves 6 -> 1.
- `breach_episodes`: no failed get-up whose movement type is checked (the seeded control was removed).
- `java_corpus_states`: one state with a doomed leg (floor lowered from 3 to 1); corpus unit states 16 -> 5.
- `java_elevation_states`: no state under a bridge (5 before); no under-bridge state in any re-collected set now.
- `building_states`: variant-exact states of a unit inside 27 -> 7, get-ups inside a building 3 -> 0, plain skids out of a building 2 -> 0.
- `legal_list_states`: one Java destroyed-gyro get-up roll (2 before); the skid on the bridge deck skip of `test_skid_unit` has no case.

The under-bridge, building get-up and skid-out-of-a-building cases want a small targeted collection (T-709).

## Review fixes

An independent review found no wrong data; its fixes:

- `test_skid_unit`: each T-705 record pins its own failure (exception, message, the sim function that draws the die), not any `IndexError` / `AssertionError`.
- The corpus slices' old-rule controls name the states they move (sha256 of the sorted ids) again, not only counts. The breach slice drops its `jump_water` control (no move state: it could not fail); its `fire_control` control moves one state (`topup/downtown_preta_hbk_s2_5` obs 12), through the heat tolerance alone, pinned by id.
- `skid_states` / `skid_unit_states` carry `megamek` (`6463b6e96d`): `collect` records it, `build` writes it (`--megamek` for this collection, older than the field); the rebuilt records are identical.
- The tools read the main checkout from git (`corpus.main_checkout`), no home path.
- `breach_replay.compare_end` compares the crippled status and the sink counts on every episode. It skipped the crippled status whenever a side torso was lost in the episode (12 calls, 3 different) and the sink counts whenever a sink location was (8 calls). Causes, now modelled: Java's observation comes before `applyDamage`, so a side torso lost in the episode is doomed, not `isLocationBad`, and its mounts are hit, not destroyed (`crippled_before_apply`, Mek.java:6948-7009, Mounted.java:1523-1534); and a sink a critical hit took and then its location was counted twice (`lost_location_sinks`; `ac10/bf2_ac10_51` obs 47). Seeded controls: `TestMoveReplay.test_doomed_state_at_the_observation`. `Unit.is_crippled` reads the applied state; whether Princess reads it mid-phase is T-708.

## Residues

T-701 (skid on past a collapse), T-702 (failed get-up dooming a breached leg), T-703 (fire plan with equal inputs),
T-704 (`rl_list_legality`), T-705 (three skids into a unit); from the review T-708 (`is_crippled` timing) and
T-709 (under-bridge and building get-up / skid-out collection), all in `docs/TODO.md`.
