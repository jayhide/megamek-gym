# Port of upstream Princess's unmoved-enemy discounts (T-332)

> **Bottom line** — *Princess unmoved-enemy discounts ported (T-332)* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's Princess discount her estimates against an unmoved enemy (her movement, her end hex's cover) exactly as the new Java?
> **A:** Yes: both fire estimates, bravery, damage taken, the 2 discounts and 3 hex labels exact on all 404 unmoved open decisions; utility exact on 318 (was 159). Her pick agrees on 540 of 849 (was 462).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t332-unmoved` (from `princess-integ` `22242b2`), megamek `39282d3e55` (dump: `rl-rank-term-dump` `3954a1b63b`)

## Hypothesis

The rank-term set ([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)) found the sim's
unmoved estimates equal to Java's bit for bit once multiplied by Java's logged discounts. Ported as Java writes
them, `myAttackFiring`, `rlEnemyFire`, and on unmoved decisions `damageExpectedTotal` and `braveryMod` go exact,
and the decisions whose only active causes are T-214 / T-332 become utility-exact (150 + 9).

## Setup

Java (megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`; method of
[2026-12-16-port-closing-incentive.md](2026-12-16-port-closing-incentive.md)):

| Piece | Java | Sim (`megamek_gym/sim/princess.py`) |
|---|---|---|
| Her estimate: maxDmg × 0.25 × movement discount, only when not sprinting and in arc | BasicPathRanker.java:366-371 | `score_move_parts` unmoved branch (`v * discount * attacker_movement_damage_discount(...)`; sprint: discount 0) |
| Enemy's estimate: maxDmg × 0.25 × terrain discount | :374-375 | `v * discount * incoming_fire_terrain_discount(board, ux, uy)` |
| `attackerMovementDamageDiscount`: 1.0 at modifier ≤ 0, 0 at AUTOMATIC_FAIL, else oddsAbove(8 + m) / oddsAbove(8); m = `Compute.getAttackerMovementModifier(lastStepMovementType)` (walk 1, run 2, skid 3, jump 3) | :168, 400-416; Compute.java:416-442, 2901-2955 | `attacker_movement_damage_discount` (`princess_physical.path_movement_type`; a clipped long-range path: its listed last step is `MOVE_ILLEGAL`, MoveStep.java:1348-1362: 1.0) |
| `incomingFireTerrainDiscount`: cover = (edge ? concealment : 0) + (partial ? 1 : 0); 1.0 at 0, else the same ratio | :432-447 | `incoming_fire_terrain_discount`, `_terrain_discount` |
| `HexPropertiesMap` labels: concealment = `getTargetTerrainModifier` of a standing reference `BipedMek` (woods level where `foliage_elev` ≥ 2), edge = concealing with an on-board neighbour at 0, partial cover = water level exactly 1; per round per board; off-board = `NOTHING` | HexPropertiesMap.java:87-153, 181-187; Compute.java:3303-3436; BasicPathRanker.java:453-461 | `hex_cover(board)`: built once per board object (woods / water never change in the sim) |
| Read on the path as listed (`path`, not `pathCopy`) | :375, 3780-3785 (dump) | end hex `ux, uy` (`clipped_from`) |

Every woods hex of the five boards is `woods:1` / `woods:2` with `foliage_elev:2`; none has jungle, smoke,
geyser, industrial or screens (checked in the board files), so concealment is the woods level of the sim's terrain.

Validation: `tests/test_princess_rank_terms.py`. T-332's fields moved to `MATCHES` (unmoved for the four estimate
terms, both subsets for the five inputs, which Java logs on every path); T-332 added to `PORTED` in
`test_utility_by_cause_set` (acting where a discount below 1 meets a nonzero estimate on an unmoved decision) and
dropped from `CAUSE_FIELDS`, `DEPENDS`, `utility` and her pick. BattleForce 2 (`princess_rank_terms_bf2`, water and a
bridge) now also pins T-332's seven fields (`test_ported_term`): partial cover is set on 135 kept paths there (none on
the open boards).

## Results

Per field, decisions mismatching / compared, open fixture (moved | unmoved), before → after:

| Field | moved | unmoved |
|---|---|---|
| myAttackFiring | 2 / 445 (T-079, unchanged) | 356 → 0 / 404 |
| rlEnemyFire | 1 / 445 (T-079, unchanged) | 179 → 0 / 404 |
| damageExpectedTotal | 161 / 445 (T-213, unchanged) | 179 → 0 / 404 |
| braveryMod | 182 / 445 (T-213, unchanged) | 384 → 0 / 404 |
| rlMoveDiscount, rlTerrainDiscount, rlConcealment, rlConcealmentEdge, rlPartialCover | 445 → 0 / 445 | 404 → 0 / 404 |
| utility (pending: T-213, T-330, T-331) | 301 / 445 (unchanged) | 389 → 230 / 404 (paths 14,581 → 11,619 of 21,802) |
| positionHoldMod (T-331) | 44 / 445 | 34 / 404 (unchanged) |

Utility exact on 318 decisions (was 159): the 150 with causes T-214 + T-332, the 9 with T-332 alone, and the 159 from
before. The cause-set counts reproduce the set entry's table exactly with T-332 judged from Java's own values.

BattleForce 2 (221 compared, 100 unmoved): the five inputs exact on all; `myAttackFiring` / `rlEnemyFire` exact on 99
of 100 unmoved decisions. The one left (Locust seed 0 round 2, 3 paths) is not a discount: the sim's potential end
positions of the unmoved RL unit include end states at the bridge (2,6) and beside it that Java's lack (10 of the 100
unmoved decisions), which moves the area's range there; accepted as `TERM_KNOWN` (T-410).

Her pick (Java's chosen path among the sim's best keys) before → after: open 462 → 540 of 849, BattleForce 2
142 → 153 of 221. Utility-exact decisions on BattleForce 2 (not pinned there; T-334 hazard) 30 → 77.

A clipped long-range path's movement discount (1.0) is not pinned by this set (her long-range decisions are left
out); Java's long-range paths in the fixtures fit it: 5 stored as `MOVE_RUN` (the clipped copy) with discount 1.0,
every other stored path has its type's discount.

### Behaviour changes

- **Princess's path rank against an unmoved enemy, every board** (whenever she moves before the RL unit): her own fire estimate shrinks with her movement
  (walk × 0.666, run × 0.399, jump × 0.200, stand × 1), so standing and short moves gain against running and jumping;
  the enemy's estimate shrinks on woods edges (light × 0.666, heavy × 0.399) and in depth-1 water (× 0.666, more with
  a woods edge), so she prefers woodline and shallow-water hexes. Deep woods (no open neighbour) get nothing.
- **Everything that reads her moves**, as for T-214: the training opponent, the reply oracle and its diagnostics,
  the search oracle's rollouts, `opponent_epsilon`'s `rank_moves`. Incidental: the sim's game reset runs to the RL
  unit's first decision, so her first move (and her hex at the first RL decision) changes in seeded games;
  `test_princess_longrange::TestRules::test_clipped_path_is_scored_where_java_reads_the_path_as_listed` read her
  hex from such a game and now pins it ((7,12) facing 0).

### Old-Java records (T-350)

`tests/sim_validation/pre_merge.py` gains an `unmoved` switch (both discounts → 1.0; off unless asked, `merged_unmoved`
restores them). Asked for by the sets that disagree under the merged rule: `princess_path_states`
(`test_princess_candidates`, `test_princess_unmoved`), `princess_longrange_states`, `princess_tie_states`,
`princess_hazard_states` (incl. `TestProneStartWaterRoll`), `princess_readiness_states` (range-0 class),
`princess_sprint_states`; each file has `test_the_merged_unmoved_rule_differs`. `princess_herding_states` replays
under the merged rule (no switch). `test_princess_unmoved::test_scoring_memos_change_nothing` runs under the merged
rule (the per-board label memo).

### Seeded sim pins moved

Not re-pinned (one re-pin at the integration of the rank-term ports). Red on this branch, green under the old rank
(both discounts patched to 1.0), each a seed or count pin on a changed trajectory, no rule assertion:
`test_terminal_reward` late endings `hbk-heat-186`, `urbie-heat-53` (first ending of a kind by seed);
`test_reply::test_reply_matches_live_princess_sprinting` (decision / sprint counts 37 / 3 → 40 / 4);
`test_pred_reply::TestEnvBlock::test_info_fields` (immobile window 276-285 no longer exercised),
`TestOracleHex::test_block_is_perfect_predictor_block` (318 → 308 decisions);
`test_observation_order::test_second_mover_sees_the_enemys_finished_move[Trebuchet]` (seeded floor n_moved 14 < 15);
`test_eval_seeding::test_stream_scheme_unchanged` (episode returns; its games run in a subprocess, so it stays red
under the in-process patch too); `test_unit_elevation::test_bridge_collapse_under_the_mover` (seeded setup: her first
move now ends on the test's bridge hex (6,4), which the test's hand-built RL move then enters; `assert_seated` finds
her on the collapsed deck: a stacking the test does not check, not a reachable game state).
`test_passive_starts::test_data_file_reproduces_the_tool` replays under the `unmoved` switch too (T-400).

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py`: 113 passed (99 + 14 BattleForce 2 T-332 pins). All
  Princess test files + `test_pre_merge.py` + `test_opponent_epsilon.py`: 462 passed.
- Unit suite (`-n 6`): 3,917 passed, 39 failed: 29 in `tests/test_game_hash.py` (reference digests, not re-recorded),
  9 seeded pins (above), 1 `test_tracking_docs` (T-350 line over budget; shortened, passes).
- `tools/validation/game_hash.py check` (not re-recorded; the references predate T-214 as well):
  `game_hashes.json` 312 of 320 games differ, `game_hashes_long.json` 87 of 88; compiled and
  `MEGAMEK_PURE_PYTHON_PATHFIND=1` give the same digest in every game.
- Parity gate: not run (at integration).
- `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

### Speed

`princess._order_keys` over the 404 unmoved decisions of the open set (103,850 ranked paths), 3 runs each, base
`22242b2` / this branch: 0.70-0.75 s / 0.75-0.82 s (+3-10 %, noise ±5 %): one discount lookup per scored path in arc
and one per path for the enemy (a per-board label array, a movement-type table).

## Conclusion

Ported exactly: every T-332 field equals Java's on Woodland, Desert Mountain 2 and BattleForce 2, depth-1 water
included, and the 159 decisions whose only pending cause was T-332 are utility-exact. Downtown (buildings, one
depth-1 water hex) is pinned by the rule only; the labels read woods and water only, and a building does not change
them in Java (partial cover is the hex's water whatever stands over it).

## Next steps

- T-330 / T-331 / T-213 port against the same set; T-331's hold credit now has its bravery inputs exact on unmoved
  decisions.
- T-410: the extra potential end positions at the BattleForce 2 bridge.
- T-350: the stored old-Java Princess sets replay under `closing` + `unmoved` until re-collected (T-208).
