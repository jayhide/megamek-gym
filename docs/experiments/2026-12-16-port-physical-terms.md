# Port of upstream Princess's physical path terms (T-213)

> **Bottom line** — *Princess physical path terms ported (T-213)* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's Princess score her best physical attack and the enemy's priced physical threat exactly as the new Java?
> **A:** Yes: both terms exact on all 849 open + 221 BattleForce 2 decisions and 7,046 re-collected physical paths; utility exact on 399 (was 318). Her pick agrees on 584 of 849 (was 540).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t213-physical` (from `princess-integ` `54c2565`), megamek `39282d3e55` (dump: `rl-rank-term-dump` `3954a1b63b`)

## Hypothesis

The audit ([2026-12-16-upstream-princess-audit.md](2026-12-16-upstream-princess-audit.md)) lists upstream 9ce93f8d46's
physical terms as the sim's largest moved-enemy gap: her own estimate is the best of right kick, both punches and each
club at plain expected damage (no P > 0.5 gate), the enemy's is priced with crits, pilot hits and kill odds, and both
to-hit guesses read the states' absolute levels. Ported as written, `myAttackPhysical` and `rlEnemyPhys` go exact on
every compared decision of the rank-term set ([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)),
and the decisions whose only remaining cause was T-213 become utility-exact.

## Setup

Java (megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`):

| Piece | Java | Sim |
|---|---|---|
| Her estimate: max(club, max(right kick, left punch + right punch)), each P × damage | BasicPathRanker.java:823-853 | `princess_physical.my_physical_damage` |
| The enemy's threat: same attacks, each expected damage + crits × 30 + pilot hits × 100 + kill × 1000 | BasicPathRanker.java:704-742 | `their_physical_threat`, `threat_value` |
| Moved enemy only, distance ≤ 1; no own damage on a sprint path | BasicPathRanker.java:857-890 | `score_move_parts` moved branch |
| `PhysicalInfo.initDamage`: value > 12 → 0; kick floor(w / 5), punch ceil(w / 10), club `ClubAttackAction.getDamageFor` (retractable blade ceil(w / 10), halved in water, hit −2); crits 0.028 × 0.611 × P, then per location (transferred inward while bad) hp × P above armor + structure (kill on HD / CT), hp × 0.611 × P above armor; pilot hits P × hp(HD); rear armor from direction 3 | PhysicalInfo.java:189-374; ClubAttackAction.java:117-118, 239-245 | `threat_value`, `expected_damage`, `_CLUBS`, `_target_locations` |
| Direction (target → shooter − target facing); her own target is `EntityState(Targetable)` (facing 0, standing, immobile) | PhysicalInfo.java:222; EntityState | `their_physical_threat`, `_my_attacks` |
| `guessToHitModifierPhysical`: arc from the path's facing (kick / club forward, punches by arm), levels at absolute heights (`PhysicalHitTable.projectedHeight`), punch: piloting + 2 / 2 / 1 per upper / lower / hand not working, impossible without the arm or shoulder; club: piloting + hit mod + upper / lower arm; kick: piloting − 2 + right-leg actuators, hip impossible; prone shooter impossible | FireControl.java:553-711; helper :363-519 | `physical_context`, `_my_attacks`, `_their_attacks`, `_punch_base`, `_club_parts` |
| `PhysicalHitTable.resolve` (punch / club / kick table by levels) | PhysicalHitTable.java:74-140 | `_hit_table` |
| `hasWorkingSystem`: slot not hit / destroyed / breached (a blown-off limb's missing slots work); a side torso's loss blows off its arm | Entity.java:6543-6555, 13897-13975 | `arm_state`, `princess_view` |

Validation:

- `tests/test_princess_rank_terms.py` (no JVM; open set 849 compared decisions, BattleForce 2 221): `myAttackPhysical`,
  `rlEnemyPhys` → `MATCHES`; T-213 added to `PORTED`; cause sets re-pinned; BattleForce 2 pins for both fields.
  Replay: an arm lost with its side torso is blown off (`reconstruct.arms_lost_with_torso`).
- `tests/test_princess_physical.py` against a re-collected `princess_physical_states.json.gz` (T-288; below).

## Results

Rank-term set, decisions mismatching / compared (moved | unmoved), before → after:

| Field | moved | unmoved |
|---|---|---|
| myAttackPhysical | 159 → 0 / 445 | 0 → 0 / 404 |
| rlEnemyPhys | 161 → 0 / 445 | 0 → 0 / 404 |
| damageExpectedTotal | 161 → 1 / 445 (T-079, KNOWN) | 0 / 404 |
| braveryMod | 182 → 3 / 445 (T-079, KNOWN) | 0 / 404 |
| utility (pending T-330, T-331) | 301 → 220 / 445 | unchanged |

Utility exact on 399 decisions (was 318). Her pick (Java's path among the sim's best keys): 584 / 849 (was 540);
BattleForce 2 169 / 221 (was 153), both physical fields exact on all 221 (1,052 adjacent paths).

Coverage on the open set: 2,721 adjacent paths; her estimate > 0 on 2,058 (kick best 1,280, punches best 777, club
best 1), the threat > 0 on 1,720 (above its damage through crits / pilot / kill on 911), club possible on 283, kick on
the punch table 152, a prone end 24, all six directions, a location lost 249.

### Old-Java physical sets (T-288, T-350)

- `princess_physical_states` **re-collected** on megamek `rl-rank-term-dump` `3954a1b63b` (Woodland mirrors, six units ×
  20 games, 683 decisions: 443 moved, 240 unmoved). The collector now stores both units' dicts of the round's
  observation and the locations lost since the previous round. `test_princess_physical`: her estimate and the enemy's
  threat, with both right kicks' guessed to-hits, exact on all 7,046 compared paths (estimate > 0 on 5,401, threat > 0
  on 5,091); flank flags and potential end positions exact (233 unmoved decisions; 7 with Java's cached set, pinned).
  Not compared (reconstruction limits, T-420): 66 decisions with a location lost since the last round (Java's
  `isLocationBad` waits for `applyDamage`), 33 where the enemy stood up or fell after its observation, 10 with a club
  in an arm lost without its torso (blown off or destroyed: not told apart), 25 prone-turn paths. Java's cached max
  range lags such a loss in 3 decisions (T-422). The old kick-only rule does not reproduce the new set
  (`test_the_kick_only_rule_differs`).
- `princess_sprint_kicks` (9 decisions, sprint cells): not cheap to re-collect (the sprint cells, T-333); replayed
  under the old rule (`pre_merge` `physical`), with `test_the_merged_physical_rule_differs`.
- `princess_melee_states` (her physical-phase choice, `melee.select_best_physical`): out of this port; T-213 narrowed
  to it.
- `tests/sim_validation/pre_merge.py` gains a `physical` switch (the old kick-only, P > 0.5-gated terms, the old
  context's elevations; on by default in `pre_merge_rules`, `merged_physical` restores the merged rule). Needed by:
  `princess_path_states` (candidates, unmoved), `_herding_`, `_longrange_`, `_tie_`, `_hazard_` (and
  `test_princess_los_state`'s expected-damage replay), `_readiness_`, `_sprint_states`, `_sprint_kicks`,
  `passive_opponent_starts.json`. Each file has `test_the_merged_physical_rule_differs`.

### Behaviour changes

- **Princess's path rank, every board, when adjacent to a moved enemy**: her own term now credits punches and the
  Preta's blade and drops the P > 0.5 gate (more often > 0, larger), and the threat she avoids is priced with crits,
  pilot hits and kill odds (much larger next to a damaged location). Net: she weighs melee range both ways harder.
- **Everything that reads her moves**: the training opponent, the reply oracle (`princess_reply_channels` and its
  diagnostics), the search oracle's rollouts, `opponent_epsilon`. Reach / known / predicted reply blocks read no rank.
- Her physical-phase choice (`melee.select_best_physical`) is unchanged (T-213).

### Seeded sim tests newly failing (not re-pinned)

Her moves changed, so the seeded games did: `test_outcome_parity::test_a_legged_princess_plays_on` (seed 120 no
longer legs her), `test_terminal_reward` late endings `jenner-heat-50`, `urbie-right-punch-34` (`hbk-heat-186`,
`urbie-heat-53` already fail on the base), `test_game_hash::test_rl_physical_cells_play_rl_attacks[hbk_woodland_rlphys]`
(1 RL attack in the seeded games, needs 3), `test_observation_order::TestBlocks::test_reach_and_reply_read_the_enemys_hex_as_final_and_it_is`
(14 qualifying decisions, needs 15), `test_princess_sprint::TestRules::test_her_sprint_is_played_as_a_sprint` (seed 1
now ends in the movement phase, a round without a `post_movement` snapshot: `KeyError`). Newly passing:
`test_observation_order::TestDecisionState::test_second_mover_sees_the_enemys_finished_move[Trebuchet TBT-5S]`.

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py` + `test_pre_merge.py`: 129 passed. All Princess test
  files + `test_pre_merge.py` + `test_opponent_epsilon.py` + `test_passive_starts.py`: 529 passed, 1 failed (the
  sprint seed above).
- Unit suite (`-n 6`): 3,929 passed, 44 failed: 35 also fail on the base (28 `test_game_hash` reference digests,
  7 seeded tests), the 6 seeded tests above, 2 tracking-doc failures since fixed (index, line budget), plus
  `test_armor_overshoot::test_princess_view_carries_it` (the view's new keys) since fixed.
- `tools/validation/game_hash.py check` (not re-recorded): `game_hashes.json` 313 of 320 differ (base 312),
  `game_hashes_long.json` 87 of 88 (base 87); compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` give the same digests.
- `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

### Speed

`princess._order_keys` over the 445 moved decisions of the open set (124,747 ranked paths), best of 12 runs at load
average 14: 0.51 s on the base, 0.56 s on the branch (about +10 %, inside the run-to-run noise of ±20 % at that
load): the terms run only on paths that end next to the enemy.

## Conclusion

Ported exactly: both terms equal Java's on Woodland, Desert Mountain 2, BattleForce 2 (water, a bridge) and the
re-collected physical set, including clubs, punches, the threat's pricing, prone and level differences. The live
sim's state (`blown_off_locs`, `locs_lost_this_phase`) carries what the replays cannot reconstruct.

## Next steps

- T-213 (narrowed): her physical-phase choice at absolute levels, with `princess_melee_states` re-collected.
- T-420: blown-off / lost-this-phase flags in the bridge observation, then compare the skipped decisions.
- T-421 / T-422: walk-typed paths past the walk MP; the cached max range after a loss.
- T-350: drop the `physical` switch as each old set is re-collected (T-208).
