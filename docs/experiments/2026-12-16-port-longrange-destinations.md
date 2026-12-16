# Princess's long-range destinations and wading cost against the new Java (T-450, T-337)

> **Bottom line** — *Port: long-range destinations, wading cost* · kind `sim-port` · verdict `confirmed`
> **Q:** Why does the new Java's MoveToContact search go to a board edge or scattered hexes, and does porting it (and T-337) make the stored searches exact?
> **A:** Paths built lazily since the merge, after the MoveToContact override: hot spots or far edge. Ported: 524 / 524 rebuildable destination sets exact; searches exact but 5 (T-455).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-longrange-dest` (from `rank-term-set-terrain` `c9fecbc`); megamek `main` `39282d3e55`
(read only), sets from `rl-rank-term-dump` `3954a1b63b` (no Java change, no re-collection)

## Question

The terrain rank-term sets ([2026-12-16-princess-rank-terms-terrain.md](2026-12-16-princess-rank-terms-terrain.md))
showed Princess's MoveToContact searches going to a board edge or scattered hexes, not the enemy's hex and ring
(guess: the behaviour tracker no longer cleared at movement start). Find the cause in the Java, port it, then T-337.

## Cause (Java, `megamek` `39282d3e55`)

- The tracker is still cleared at movement start (`Princess.initMovement`, Princess.java:4701; the guess is wrong).
- `PathEnumerator.recalculateMovesForWorker` no longer builds the long-range paths: it marks them pending
  (PathEnumerator.java:311-312, :407-408); `getLongRangePathsFor` (:716-729) builds them at their first use, from
  `Princess.getMovePathsAndSetNecessaryTargets` (Princess.java:4418-4420). The pre-merge Java built them with the unit
  paths, while she was `Engaged`.
- On a MoveToContact decision the first use comes after `PathRanker.rankPaths` sets the tracker to `MoveToContact`
  (PathRanker.java:244-246), so `updateLongRangePaths` takes its `MoveToContact` branch (:508-521): the enemy heat map's
  hot spots (`Princess.getEnemyHotSpots`, :6068; `HeatMap.getHotSpots`, HeatMap.java:310-330) into a `HashSet`, or with
  none the far edge's hexes in her board cluster (`BoardUtilities.determineOppositeEdge`, :1975-1988, `START_ANY`
  under fixed coordinates: the edge opposite the closest; `BoardClusterTracker.getDestinationCoords`, :129-168).
  When the list is first used with no valid unit path (`validatePaths`' fallback, PathRanker.java:415) the tracker
  is still `Engaged`: the ring, kept for the rest of the call.
- Built at first use, the search sees the enemy where it stands at her ranking (not the hex her unit paths were found
  around, `RoundPaths.calc_hex`).
- The enemy heat map (`initEnemyHeatMaps`, Princess.java:6102: trim 0.5, decay -200) changes once a round in
  `endOfTurnProcessing` (`updateEnemyHeatMaps`, :6131): the RL unit's hex gains its weight, `retrieveBV()` (-1 on the
  client object, new since the morale check: the initial BV) less 100 × max(jump, walk MP) at the end phase; then
  `ageMaps`. A Jenner (875 − 700 = 175 < 200) leaves no hot spot until heat cuts its walk MP; a Hunchback's last
  hexes stay for several rounds.
- T-337: `MovePathTerrainCost.forFinalStep` (MovePathTerrainCost.java:62-91) on every `addStep` of a ground path
  (turns and the first `CLIMB_MODE_ON` on her own hex included): water costs max(0, run − walk) + 1 (depth 1) or 3;
  a jump into depth-1 water is clamped at 0.

## Verification (measured, no JVM)

`test_long_range_destinations` (new, `tests/test_princess_rank_terms_terrain.py`): every logged search of the five
new-Java sets, the sim's destination list against Java's, order included. The heat map is rebuilt per game from the
end-phase log (`hm_age`: every unit's hex) and the next round's decision record (the RL unit's walk / jump MP).

| Set | searches | before | after: same | not rebuildable (no end-phase record) |
|---|---|---|---|---|
| water | 104 | 1 same, 103 other | 89 | 15 |
| Downtown | 377 | 377 other | 348 | 29 |
| sprint | 89 | 89 other | 86 | 3 |
| open | 83 | 83 other | 1 | 82 (set has no end-phase log) |
| BF2 | 34 | 34 other | 1 | 33 (same) |

Every rebuildable set is exact (414 hot-spot sets, 110 edge sets). Before the port the probe with Java's weight
read at the decision round's walk MP instead of the next round's put 8 / 6 / 9 sets off: the end-phase MP is
load-bearing.

`test_long_range_search` (rewritten: every logged search, from the sim's destinations, the enemy where it stands):

| Set | ground paths off: before T-337 | after | jump | closest destination |
|---|---|---|---|---|
| water | 25 (7 wading) | 4 | all same | all same |
| Downtown | 5 (5 wading) | 0 | all same | all same |
| sprint / open | 0 | 0 | all same | all same |
| BF2 | 12 (11 wading) | 1 | all same | all same |

The 5 left: her leg armor is gone, and Java's search never steps into water there (`underwaterLegBreachCheck`,
DestructionAwareDestinationPathfinder.java:281-283, in the old Java too, never ported); with the rule all 5 are
exact (probe). T-455.

`test_long_range_list_terms[water]` (list from Java's own destinations): 2,048 → 2,107 kept paths found, 88 → 92
decisions, fall terms off 22 → 14. Its single-decision residuals were T-450's; they do not depend on the
destinations (T-456).

## Behaviour changes

- Her long-range list under MoveToContact (open and terrain boards): destinations are hot spots / far edge; the
  search sees the enemy's current hex; every wading step costs more (the search avoids water). Engaged decisions are
  untouched. Side by side on seeded engage-policy games (outcome-parity cells, 6 mirrored units, 10 seeds, 20 rounds;
  the same state, both rules): picks differ on 23 / 59 BF2, 20 / 73 Desert, 94 / 183 Downtown, 25 / 68 Woodland
  non-Engaged decisions; 31 Downtown MoveToContact decisions become `NoPathToDestination` (no path to the edge / hot
  spots), 0 Engaged picks differ.
- `reply.predict_replies` (reply blocks) and the search oracle (Game clones) follow her new list.
- `passive_opponent_starts.json` is stale on this rule too (T-400; not re-measured).
- Long-range search time on the 522 rebuildable terrain searches: 2.3 → 3.8 ms per search (ground + jump, edge
  destinations need the board clusters; a loaded workstation, one run each).

## Tests

- Old-Java records keep their rule through a test-side switch: `pre_merge_longrange` / `merged_longrange` (a separate
  block at the end of `tests/sim_validation/pre_merge.py`), applied in `test_princess_longrange`, `_hazard`,
  `_readiness`, `_sprint`, `_los_state` and `test_passive_starts`; `test_the_merged_longrange_rule_differs` and
  `test_pre_merge.py::test_first_import_under_a_longrange_patch` hold it load-bearing.
- Full unit suite (`-n 6`) against the base `a96c2d3`: 41 failures on the base (stale game-hash references and
  seeded tests from the earlier rank-term merges), the same 41 here plus 3 new, all seeded trajectories, none
  re-pinned: `test_loss_anatomy::test_rlphys_arm_is_rl_physical_princess` (no RL attack left in its sample),
  `test_rl_physical::test_princess_mode_is_the_patched_rlphys_game[pair2]` (1 RL attack, wants 3),
  `test_pred_ablate::TestStayRule::test_random_lockstep_rule` (a new state its test-side posture rule misreads,
  T-458). Among the base's: `test_reply::test_reply_matches_live_princess_sprinting` now 44 rounds compared, all
  44 equal (the oracle follows her new list); `test_princess_sprint::TestRules::test_her_sprint_is_played_as_a_sprint`
  0 sprints (T-457).
- `game_hash.py check`: 315 / 320 and 88 / 88 games differ (base: 313 / 320, 87 / 88; references not
  re-recorded); compiled and pure-Python digests identical.

## Next steps

1. T-455 (leg-breach water rule, S): flips the 5 search pins.
2. T-456 (list residuals, S).
3. T-400: re-measure the passive starts after the rank-term batch, with this rule.
