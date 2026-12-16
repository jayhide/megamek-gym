# Three small Princess ports against the new Java: leg-breach water rule, hot spot, sprint scoring (T-455, T-338, T-333)

> **Bottom line** — *Port: leg-breach water, hot spot, sprint score* · kind `sim-port` · verdict `confirmed`
> **Q:** Do the leg-breach water rule, the hot spot's distance bound and the sprint exposure penalty make their new-Java pins exact?
> **A:** Yes: searches 5 → 0 off, hot spots 11 → 0, sprint penalty 57 → 0 decisions; nothing else moves on the new-Java sets. Old-Java hazard set: 10 more decisions exact. T-457 was the test's assumptions.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-small-terrain` (from `port-longrange-dest` `5092bc5`); megamek `main` `39282d3e55` (read
only, no Java change, no re-collection, no JVM)

## Question

Three small rules the terrain rank-term sets ([2026-12-16-princess-rank-terms-terrain.md](2026-12-16-princess-rank-terms-terrain.md),
[2026-12-16-port-longrange-destinations.md](2026-12-16-port-longrange-destinations.md)) pin with an owner: port each,
flip its pins, keep the old-Java stored sets on their rule through test-side switches.

## Rules (Java, `megamek` `39282d3e55`)

1. **T-455, leg breach.** `DestructionAwareDestinationPathfinder.processChild` drops a non-jump child whose final hex has
   water (`terrainLevel(WATER) > 0`, bridge hexes included) when `getNumBreachedLegs() > 0`
   (DestructionAwareDestinationPathfinder.java:281-283, :359-367; CachedEntityState.java:194-211: a biped's legs with
   armor ≤ 0). The pre-merge Java has the same rule (no switch). Sim: `princess_longrange._Search` (`leg_breached`).
2. **T-338, hot spot.** `HeatMap.getHotSpot(test, true)` keeps the nearest top-rated entry: `shortestRange` = the
   distance (HeatMap.java:356-403, loop :391-400). The pre-merge Java set it to `Coords.direction` after the first nearer
   entry (old HeatMap.java:373-380), which the sim copied. Sim: `princess_heatmap.FriendlyHeatMap.hot_spot`.
3. **T-333, sprint scoring.** `evaluateMovedEnemy` scores no own weapon or physical damage on a sprinting `pathCopy`
   (BasicPathRanker.java:874-883; `isSprintingPath`, :929-933); `calculateSprintExposurePenalty` (:1010-1056, summed at
   :2248-2265) subtracts 250 (:118-120) when the clipped sprint ends within the enemy's `getMaxWeaponRange` =
   `ArtilleryReach.maxWeaponRange` (ArtilleryReach.java:137-167; no physical floor for a biped) of its hex, or, while it
   has not moved, of its movable area's closest point (`findSprintThreat`, :961-989); never under `ForcedWithdrawal`
   (off). The unmoved estimate's own damage was already 0 (movement discount, :366). Sim: `princess.sprint_forfeits_attacks`,
   `princess.sprint_exposure_penalty` (the sprint term's own lines of `score_move_parts`).

## Results (measured, no JVM)

| Pin | before | after |
|---|---|---|
| `test_long_range_search`: ground paths off (water / BF2) | 4 / 1 | 0 / 0 (every compared search exact) |
| `test_long_range_list_terms[water]`: decisions compared | 92 | 96 (4 more decisions' kept paths found; off only on T-330 / T-331 fields) |
| `test_hot_spot`: anchor off (water / Downtown / sprint, all tied) | 5 / 5 / 1 | 0 / 0 / 0 |
| `test_long_range_list_terms[sprint]`: `sprintExposurePenalty` off | 57 of 69 decisions | 0 (1,303 sprint paths exact) |
| every other term, filter, pick and ranked-set pin of the terrain module | — | unchanged |

Old-Java stored sets (rule shared, no switch), T-455: `test_princess_hazard` BattleForce 2 "behaviour is not Java's" 13 →
3 (10 pondleg decisions with a destroyed leg now compared, all exact; the north Locust seed 4 round 14 long-range list,
once "listed more often in Java's list", exact): every-rank-exact decisions 125 → 136. `test_princess_los_state`: 5 more
decisions, 117 more paths exact. `test_princess_sprint` `c1_bf_park`: "search differs" 1 → 0. Re-pinned to the
re-measured counts. Left: 2 prone one-legged decisions where Java finds a long-range path and the sim does not (T-500).

## Tests

- Old-Java records keep their rules through test-side switches next to the long-range block of
  `tests/sim_validation/pre_merge.py`: `pre_merge_hot_spot` / `merged_hot_spot` (applied in `test_princess_herding`,
  `test_princess_unmoved`; each with `test_the_merged_hot_spot_rule_differs`), `pre_merge_sprint_penalty` /
  `merged_sprint_penalty` (`test_princess_sprint`'s `TestAgainstJava`; `test_the_merged_sprint_rule_differs`);
  `test_pre_merge.py::test_first_import_under_a_small_terrain_patch` (3 cases). Rule test
  `test_princess_herding::test_hot_spot_bound_is_the_distance` replaces `..._is_a_direction`.
- T-457: two wrong assumptions of `test_her_sprint_is_played_as_a_sprint`. A game that ends in the movement phase logs its
  round without phase snapshots (game.py, the movement-phase `_check_game_end` branches): the KeyError. And she does not
  sprint unprompted: the new Java picks a sprint on 1 of the sprint set's 649 decisions, the sim on none of 12 seeded games
  probed. The test now skips snapshot-less rounds and pays sprint paths a test-side bonus (the penalty hook), so she picks
  any listed sprint: 7 sprints in its 4 games, none firing.
- Gates: both rank-term modules, `test_pre_merge.py`, every `tests/test_princess*.py`, `test_passive_starts.py`,
  the reply tests: all pass but 3 seeded failures of the base (`test_reply::test_reply_matches_live_princess_sprinting`
  44 vs 37 rounds, unchanged; `test_pred_reply::TestEnvBlock::test_info_fields`, unchanged;
  `test_pred_reply::TestOracleHex::test_block_is_perfect_predictor_block` 358 → 323 vs 318). `ruff` clean.
- Full unit suite (`-n 6`, 15 GB cap; a 10 GB cap killed both runs at about 85 %): base `5092bc5` 44 failed / 4,187 passed, this branch 43 / 4,194: the same 43 (stale game-hash references and seeded trajectories from the earlier merges), less T-457's; none new, none re-pinned.
- `game_hash.py check tests/data/game_hashes.json`: 315 / 320 games differ (base 315 / 320; references not re-recorded); compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` digests identical.

## Behaviour changes

- Her long-range ground search with a leg's armor gone avoids every water hex (her MoveToContact moves with a breached leg
  near water; some become `NoPathToDestination`).
- Her herding anchor: among tied top-rated hot spots the nearest (before: the first entry, often).
- With `allow_sprint`: a sprint path against a moved enemy scores no own damage, and a sprint ending within the enemy's
  maximum weapon range pays −250 (sprints into contact nearly vanish). Without the option nothing changes.
- The reply oracle (`reply.predict_replies`) and the search oracle follow all three.
- `passive_opponent_starts.json` stays stale (T-400).
- Timing on the sprint set (one loaded workstation, two runs each, base / after): long-range search 2.89-3.06 /
  2.93-3.28 ms per search (88 searches, ground + jump); `princess._order_keys` 1.91-1.97 / 1.92-2.07 ms per decision
  (620 decisions, 195,575 paths: unit paths and long-range lists): no change beyond the noise.

## Next steps

1. T-500 (2 old-Java one-legged decisions): needs a search log, after T-208's re-collection; S.
2. T-338's collapse half after T-454.
