# Port of the merged Java's cover and jump-into-water rules (T-210, T-211)

> **Bottom line** — *Cover and jump-into-water rules ported to the merged Java* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim match the merged MegaMek's water / building cover, inside hit table, jump-into-water PSR and basement roll exactly?
> **A:** Yes on every new live case (water cover 17, building cover 26, jump water 5, basement 5 tests). Pre-merge fixtures replay under switched-back rules until T-208 re-collects them (T-350).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-cover-water`, megamek `39282d3e55` (upstream `1ead294a6b` + bridge, Java 21, Total Warfare)

## Hypothesis

The upstream merge (T-208; audit `2026-12-16-upstream-rules-audit.md`) changed five rules the sim
mirrors. Ported as written in Java, each live comparison against the merged Java is exact, and each
fails with the old rule (the seeded control).

## Setup

Rules (merged Java file:line) and the sim change:

| Rule | Java | Sim |
|------|------|-----|
| A standing mek in depth-1 water: +1 "target has partial cover (water)", only when the line gave none; not for a weapon in a WET location (that weapon gets the table only); Princess's fire-phase plans rate shots at this real number (only the path ranker's guess, unused by the harness's quick estimate, adds the +1 regardless) | `PartialCover.isInPartialWater` PartialCover.java:83-93; ComputeTerrainMods.java:256-260, 293-295; ComputeToHit.java:340; plans: FireControl.java:2377, 2416-2423, WeaponFireInfo.java:1084-1085 (guess: FireControl.java:1035-1049) | `firing.water_cover_plus`, `weapon_submerged`, `compute_to_hit` (`_make_shot` too; live `test_val_water_cover.py::test_submerged_weapon_plan`) |
| Short-building cover: the target's level one below the roof (`relHeight() == BLDG_ELEV`), was `== 1` | WeaponAttackAction.java:796-817 | `firing.short_building_cover` |
| One +1 for cover, never two (line cover and short building / water do not stack) | ComputeToHit.java:694-709; LosEffects.java:1176-1186 | `compute_to_hit` single `or`; `firing.partial_cover_plus` |
| Inside one building: hit table "above" / "below" from the attacker's `getElevation()` (was 1 standing, 0 prone) | ComputeToHit.java:483, 2102-2107; ComputeTerrainMods.java:379-393 | `firing.inside_hit_table` |
| A jump landing in water: base piloting + 0 at every depth, trigger "jumping into depth N water" (walking keeps -1 / 0 / +1) | Entity.checkWaterMove, Entity.java:9672-9678; callers MovePathHandler.java:1656, SharedUtility.java:641, TWGameManager.java:9963-9967 | `movement.jump_water_psr_modifier` in the jump landing (Python and the compiled pathfinder's probability list), `game_movement._resolve_jump_water_psr`, `_displace` of a unit that jumped, `princess_paths._climb_off_landings`, `princess_longrange._jump_psr` |
| Basement roll 9: ONE_DEEP_NORMAL_INFANTRY_ONLY (was none); a biped mek never goes down into it (`canGoDown`), `depth(true)` counts it | Building.java:318-340, 352-362 | `game_movement._roll_basement`; `BASEMENT_DEPTH[5] = 1` already held |

Validation (all against megamek `39282d3e55`, `--port 44000`, 4 JVMs):

- `tests/test_val_water_cover.py` (existing, 15 tests): the 6 failing cases pass. New Java says "Cannot
  shoot in to or out of water." where the old said "LOS blocked" (`WaterBlocksShot`,
  ComputeToHitIsImpossible.java:171-172): `compare_reports` reads both as no line. Coverage now
  requires the "(water)" +1 (`java_water_cover`). Before the port (diagnostic plugin forcing
  `water_cover_plus` False): 4 fail. Review additions (17 tests): `test_submerged_weapon_plan`
  (`compare_plans`: the sim's plan to-hit of every weapon in Java's fire plan; `water_depth2_depth1`,
  the Locust's Medium Laser from (7, 8) depth 2 at the Jenner in (7, 7) depth 1: Java 5 / 4 / 4 / 4,
  sim 6 / 5 / 5 / 5 before the fix, equal after) and `TestOldRules` (`pre_merge_rules(cover)` fails
  exactly `water_from_bank` and `deck_from_pond`).
- `tests/test_val_building_cover.py` (new, 26 tests): the 7 B4 building duels, `same_building_floors`
  and 3 new duels (`upper_floor`, `ground_floor_two_storey`, `line_and_short`;
  `building_fire.COVER_FIRE_FIXTURES`): exchange replays, every firing report's cover / table, coverage
  floors; `TestOldRules` controls (old predicate, old table, two +1s) each fail.
- `tests/test_val_jump_water_psr.py` (new, 5 tests): a Jenner's legal-move odds for every jump into
  water (BattleForce 2 depth 1; Downtown (7, 7) depth 1 and (7, 8) depth 2) and the landing roll; the
  walking-table control differs in depth 1 only. No supported board has depth 3.
- `tests/test_val_basement.py` (new, 5 tests): Java's deployment basement rolls on Downtown (1, 6),
  seeds 20 / 13 / 3 / 22 / 4 / 5 (rolls 9, 2, 3, 10, 11, none) through `_roll_basement`; with the old
  table seed 20 fails. `TestSharedBoard`: the sim's roll works on a snapshot of the cached board.

## Results

Behaviour changes (all measured on this branch unless marked):

- **Firing**: +1 to-hit for a standing target in depth-1 water (both sides' fire, Princess's plans);
  short-building cover moves from "ground floor of any building" to "one level below the roof";
  inside-building hit tables follow the attacker's elevation.
- **Princess**: her fire plans see the water +1 (not for a submerged weapon: the fire phase takes the real to-hit);
  her jump odds into water and long-range jump probabilities use the flat 0 (depth 1 harder, depth 3+
  easier).
- **Movement**: jumps into depth-1 water are harder (target +1), depth 3+ easier (-1), in the RL
  legal list's `success_probability`, the < 0.3 path pre-filter, the move's roll and a displaced unit
  that had jumped.
- **Basement**: a 9 gives a one-deep infantry-only basement (in-place falls from height 1 there:
  pinned by `test_buildings_inside.py::TestRule::test_in_place_fall_from_the_basement_roll_of_9`, not live).
- **Observation (`obs_los_rule` only, off by default)**: the defensive / offensive cover values are
  `firing.partial_cover_plus`, so they now include the water and short-building +1. Default
  observations are unchanged.
- **Reward / planes (incidental)**: `ExpectedDamage` and the reply blocks' expected-damage planes
  read `compute_to_hit`, so they change where a unit stands in depth-1 water or by a short building.
  `CoverReward` (woods) is unchanged.

Stored pre-merge fixtures (not re-collected) now replay under the old rules through
`tests/sim_validation/pre_merge.py` (a monkeypatch per test file), each with a test that the merged
rules differ on the record (T-350):

| Fixture / test | Rule switched back | Merged rules differ in |
|----------------|--------------------|------------------------|
| `test_java_corpus.py` | cover, jump water | 32 fire states (depth-1 water), 65 move states (jumps into water) |
| `test_java_corpus_breach.py` | cover, jump water | 31 fire states |
| `test_buildings_fire.py` (4 duels), `test_buildings_same.py::TestFloorDuel` | cover | the duels' cover / table rolls |
| `test_breach_replay.py::TestMoveReplay` | jump water | failed depth-1 jump rolls (target one higher) |
| `test_princess_readiness.py` | jump water | her readiness-class ranks (BattleForce 2 deck landings) |
| `test_legal_list_fixes.py::TestProneJump`, `test_buildings_inside.py::TestInsideProbes` | jump water | jump odds into water (Downtown (7, 7), BattleForce 2) |
| `test_princess_hazard.py::TestAgainstJava`, `test_princess_sprint.py::TestAgainstJava` | jump water | her ranks / hazards of jump paths into water |
| `test_overshoot_replays.py` (breach set) | jump water | as `test_breach_replay.py` |
| `test_skid.py::TestAgainstJava`, `test_buildings_inside.py::TestSkidIntoBuilding` | basement (`pre_merge_basement`) | `skid/dt_jenner_3:0`: Java's 9 was no basement |

Sim-only pins moved (measured): `test_pred_reply.py::TestOracleHex` decisions 286 -> 308, valid / with a
fall (285, 27) -> (307, 17): new trajectories. `test_game_hash.py` fails on `jenner_downtown_sprint` and
`jenner_bf2_jumpaction` (python and compiled): jumps into water change those games; not re-recorded
(the integrated tree's re-record).

Exchange replays pinned exactly (`PLAN_CHOICE_RESIDUE`, not tolerances): `water_from_bank`,
`deck_from_bank` (T-212 heat tolerance, T-339 plan valuation) and `upper_floor` (T-339).

Live suites run on the merged Java beside the new files: `test_val_water_jump.py`,
`test_val_downtown.py`, `test_val_bridge_fields.py` pass; `test_val_fire_exchange.py` (13),
`test_val_fire_plan.py` (6) and `test_val_pilot.py` (7) fail identically with the pre-merge rules
switched back, so not from this port (T-352). Unit suite: `test_heat_capacity.py` Preta fails on
the merged data with or without the port (master's T-291).

Whole-game parity gate (`outcome_parity.py gate --workers 4`, tree `c8c1a14599`, 61 cells, 25,000
games, measured): one MOVED group, none BRANCH.

- `princess__jenner_v_jenner__battleforce2__park3-13`: WIN gap +1.5 -> +10.0, LOSS -2.0 -> -7.8.
  Cause: the parked Jenner stands on (3, 13), depth-1 water, for the whole game: Princess's fire at
  it now takes the water +1 (and the RL jumps into that water roll one harder); the cell's Java
  reference is the pre-merge Java, which had neither. Expected to close when T-208 re-collects the
  reference on the merged Java (T-350); not re-recorded.

Game-hash gate (`game_hash.py check`, tree `a2e12cb`, measured; not re-recorded): `game_hashes.json`
61 of 320 games differ (jenner_bf2 8, jenner_bf2_jumpaction 7, jenner_bf2_reply 8, jenner_downtown 6,
jenner_downtown_sprint 5, urbie_bf2 7, urbie_downtown 6, urbie_downtown_rlphys 6, locust_bf2 2,
locust_bf2_sprint 2, locust_bf2_1v2 1, preta_bf2 1, treb_bf2 1, treb_downtown 1);
`game_hashes_long.json` 16 of 88 (jenner_bf2_jumpaction_long 8, urbie_downtown_long 4,
urbie_downtown_rlphys_long 4). With the pre-merge switches applied (cover, jump water, basement) both
references are IDENTICAL, so every difference is this port's.

Review fixes (tree `ac9d559`, measured): Princess's fire-phase plan no longer adds the water +1 for a
submerged weapon (`princess_guess` removed); the three `PLAN_CHOICE_RESIDUE` pins are unchanged. Gate:
the same single MOVED group with the same numbers (park3-13, WIN +10.0, LOSS -7.8), none BRANCH.
Game-hash check: still 61 of 320 and 16 of 88 games differ (not re-recorded).

**Integration** (branch `sim-integ-1216`: master `dc2c9cd` + this branch + `port-melee-getup`, merge
`b71d206`; conflicts in `docs/TODO.md` and the index only; measured). `ruff` clean. Unit `-n 6`:
3,612 passed, 7 failed (6 `test_game_hash`, Preta T-291), 386 s. Parity gate: the same single MOVED
group (park3-13, WIN +10.0, LOSS -7.8), none BRANCH. Game hash before re-recording: 78 of 320 and 18
of 88 games differ, the exact union of the two branches' sets (cover 61 / 16, melee 22 / 3, overlap
5 / 1), the same games compiled and pure Python. Live validation on the new Java (`39282d3e55`): 288
passed, 41 failed of 329; against master's 48 the water-cover 6 and the leg-loss get-up record pass,
no new failure (`[legged_prone_trace]` now stops at T-360). Integration 25 / 26:
`test_validate_caches_los[rl_prone]` ended by a Java victory in round 1 before the RL unit moved
first, a Java-only game whose harness files are master's. Re-recorded on `b71d206` (both forms
IDENTICAL); unit suite after: 3,618 passed, Preta T-291 alone failing.

## Conclusion

Both T- lines are ported and pinned live; T-210 and T-211 are deleted. What stays: the old-rule
switches until re-collection (T-350), the Princess water-entry estimate's jump branch when T-334 is
ported (T-351).

## Next steps

- T-350 with T-208's re-collection; T-351 with T-334; T-352 triage.
