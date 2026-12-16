# Port of upstream Princess's position-hold credit (T-331), on the merged T-213 + T-330 ports

> **Bottom line** — *Princess position-hold credit ported (T-331)* · kind `sim-port` · verdict `ported`
> **Q:** With T-213 and T-330 merged, does the sim's Princess credit holding a position exactly as the new Java, and how much of her score is then exact?
> **A:** Yes: hold credit, quality and water labels exact on all 849 open + 221 BattleForce 2 decisions; utility exact on 846 of 849 (merge 768; the 3 left are T-079) and her pick agrees on 849 of 849.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t331-hold` (merge commit `42dc4fb` of `port-t213-physical` `d0d76d8` + `port-t330-posture` `df99f2b`, then the port), megamek `39282d3e55` (dump: `rl-rank-term-dump` `3954a1b63b`)

## Hypothesis

The rank-term set ([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)) found that T-331's
credit needs T-330's posture (its cap) and T-213's bravery inputs (its quality). With both merged, the credit ported as
Java writes it makes `positionHoldMod`, `positionQuality`, `rlHeatSinkBoost` and `rlHeatSinkHex` exact on both stored
sets, and every open decision whose only pending cause was T-331 becomes utility-exact; her pick then agrees with Java
on every open decision up to the tie-break (T-335).

## Step 1: the merge (`42dc4fb`)

Both ports kept: `score_move_parts` has T-213's physical terms and T-330's posture gate; `pre_merge` keeps both switches
(`physical` on by default, `posture` off unless asked; `test_passive_starts` asks for both). Counts re-measured on the
merged tree, not combined from the two branches:

| Set | utility exact | her pick | T-213 alone | T-330 alone |
|---|---|---|---|---|
| open (849) | 768 | 823 | 399 / 584 | 613 / 766 |
| BattleForce 2 (221) | 172 (not pinned) | 212 | — / 169 | 131 / 194 |

One test change beyond the re-pins: the three divided-line decisions (T-079, `KNOWN` on `braveryMod`) have every audited
cause ported once both branches are in, but their utility stays off. `_causes` now counts a field's `KNOWN` gap on the
decision as a cause of its own, so they form the set `(T-079, T-213, T-214, T-330): 3` (the T-213 + T-214 + T-330 set
drops 73 → 70) instead of failing the exactness assertion. Mismatches left after the merge (open, decisions / compared,
moved | unmoved): `braveryMod` 3/445 (T-079), `damageExpectedTotal` 1/445, `myAttackFiring` 2/445, `rlEnemyFire` 1/445
(all T-079), `positionHoldMod` 44/445 | 34/404, `positionQuality` / `rlHeatSinkHex` all (absent), `rlHeatSinkBoost`
329/445 | 301/404 (absent), `utility` 47/445 | 34/404. Seeded tests failing on the merged tree fail on both parents too.

## Setup (step 2)

Java (megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/` unless named):

| Piece | Java | Sim |
|---|---|---|
| Credit: 0 for a path that moves a hex (`pathCopy.getHexesMoved() > 0`), an airborne aero or a withdrawing unit, or beyond `THREAT_CONTACT_RANGE` (15) from the closest enemy at the clipped end hex | BasicPathRanker.java:2400-2412, 152 | `princess_hold.position_hold_credit` |
| Quality = P(success) × max damage estimate × heat-sink boost − expected damage taken (hazard included); ≤ 0 → no credit | :2414-2421 | same |
| min(cap × min(quality, 15 × aggression) + 5, 15 × aggression); cap 0.8 DEFEND / 0.4 ATTACK (`resolvePosture`), margin 5 (`ESTIMATE_NOISE_MARGIN`) | :2423-2437, 160, 181, 190-191 | same; posture = `score_move_parts`' `defend` |
| Added after the facing / self-preservation / sprint terms, before aerospace and off-board | :2244-2245, 2266 | `score_move_parts`: `utility += hold_mod` after facing (the omitted terms are 0) |
| Boost: 1 off water (`HexProperties.heatSink` = depth ≥ 1 of the end hex), else wet / dry sustained damage at max(1, ⌈distance⌉) if wet > dry > 0 | :2447-2476; HexPropertiesMap.java:124, 136 | `heat_sink_sustain_boost` |
| `DamageProfile.of`: weapons not crippled, ammo weapons with shots left (AMS included: damage 2, heat 1, range 1); per range: bracket (+2 medium, +4 long), minimum-range modifier, P = oddsAbove(gunnery + mods) / 100; cluster: expected hits (2d6-weighted row / 36) × damage per shot × P; variable damage by bracket | DamageProfile.java (`of`, `WeaponContribution.of` / `resolve`, `expectedClusterHits`); ISAMS.java:63-70 | `_profile_weapons`, `_weapon_at_range`, `expected_cluster_hits` |
| `bestSustainedDamage`: stable sort by expected damage per heat (heat 0 first, always fired), fire while heat ≤ budget | DamageProfile.java (`bestSustainedDamage`) | `sustained_damage` |
| Dry budget `getHeatCapacity`; wet `getHeatCapacityWithWater` = capacity + min(sinks underwater, 6): none on a bridge deck (elevation ≥ 0), all when prone or in depth ≥ 2, the leg sinks in depth 1 | Mek.java:2428-2460 | `water_heat_capacity`; `princess_view` carries `heat_capacity`, `water_bonus_1` / `_deep` (`heat.compute_water_heat_bonus`), `gunnery`, per-weapon `heat`, `cluster_size`, `per_missile` |
| Dump: `positionQuality`, `positionHoldMod` on every path (0 on early exit), `rlHeatSinkBoost` on zero-hex paths in contact, `rlHeatSinkHex` of the path as listed | dump branch BasicPathRanker.java:3786-3790 | `parts` |

Old-Java records: `tests/sim_validation/pre_merge.py` gains a `hold` switch (`princess.position_hold_credit` → 0; on by
default in `pre_merge_rules`, as `physical`: every old set predates the credit). Measured with it off: load-bearing for
`princess_path_states` (candidates), the herding fixture (herding, unmoved), tie, hazard, readiness and the sprint
states; not for longrange, LOS state, the physical set or the passive starts. Each load-bearing file gains
`test_the_merged_hold_rule_differs`; `test_pre_merge` covers the switch.

## Results

Rank-term set, decisions mismatching / compared (moved | unmoved), merged tree → this branch:

| Field | open moved | open unmoved | BF2 moved | BF2 unmoved |
|---|---|---|---|---|
| positionHoldMod | 44 → 0 / 445 | 34 → 0 / 404 | 22 → 0 / 121 | 2 → 0 / 100 |
| positionQuality | 445 → 0 | 404 → 0 | 121 → 2 (T-471) | 100 → 0 |
| rlHeatSinkBoost | 329 → 0 | 301 → 0 | 97 → 0 | 72 → 0 |
| rlHeatSinkHex | 445 → 0 | 404 → 0 | 121 → 0 | 100 → 0 |
| utility | 47 → 3 (T-079) | 34 → 0 | 34 → 16 | 15 → 15 |

Utility exact on 846 of 849 open decisions (`UTILITY_EXACT`, was 768); cause sets unchanged (T-331 judged from Java's own
`positionHoldMod`). Her pick: open 849 of 849 (`CHOICE` → `MATCHES`, was 823), BattleForce 2 220 of 221 (was 212; not
pinned). BattleForce 2 pins T-331's four fields too (`T331_FIELDS`), `positionQuality` with the accepted gap T-471.

Every stored boost is 1: no heat-limited unit (Hunchback 14 heat on 13 sinks, Jenner 15 on 10) stood still in water
within 15 hexes in either set. The wet / dry arithmetic is pinned on hand cases restated from Java's source
(`tests/test_princess_hold.py`), not against Java (T-470).

### Utility mismatches left, by owner

- Open, 3 moved decisions (7 paths): the divided lines Java sees through (T-079: Woodland Locust 5 / 6 round 2, Trebuchet
  3 round 5), through `myAttackFiring` / `rlEnemyFire` into bravery.
- BattleForce 2, 31 decisions: the water hazard `damageExpectedPath` (T-334) 23; water-entry PSR forgiveness (T-334,
  successProbability 0.9958 vs 0.916) 2; the Preta at the road hexes (3,4) / (3,5) / (4,5), piloting rolls the sim scores
  and Java's successProbability does not (new **T-471**) 5; the bridge end states of the unmoved RL Locust (T-410) 1.

### Seeded sim tests newly failing (not re-pinned)

Relative to the merged tree's unit suite (`42dc4fb`: 46 failed, 3,958 passed; 29 of them `test_game_hash` reference
digests): one, `test_game_hash::test_rl_physical_cells_play_rl_attacks[preta_desert_rlphys_random]` (RL hits 1 < 2 in
the seeded reference games; a trajectory floor, her moves changed). The merged tree's 17 seeded failures stay red
(trajectory pins of the two ports, listed in their entries, plus `test_pred_reply` `test_info_fields` /
`test_block_is_perfect_predictor_block`, `test_reply::test_reply_matches_live_princess_sprinting`,
`test_aux_head` `test_valid_iff_rl_moved_first...`, `test_eval_seeding::test_stream_scheme_unchanged`,
`test_observation_order::TestRoundLog::test_one_entry_per_round_in_order`, `test_loss_anatomy` both,
`test_terminal_reward` `[hbk-woodland-cap3]`, `test_unit_elevation::test_bridge_collapse_under_the_mover`); none
newly passes.

### Behaviour changes

- **Princess's path rank, every board:** a zero-hex path within 15 hexes of the enemy with a positive exchange earns up
  to 0.4 × quality + 5 (ATTACK) or 0.8 × quality + 5 (DEFEND), at most 37.5: she holds a good firing position instead
  of shuffling for a movement modifier, harder under DEFEND. In water, a heat-limited unit (HBK, Jenner) values standing
  still more.
- **Everything that reads her moves**: the training opponent, the reply oracle (`princess_reply_channels` and its
  diagnostics; its preview already carries the posture, which the cap reads), the search oracle's rollouts (clones),
  `opponent_epsilon`'s `rank_moves`. Reach / known / predicted reply blocks read no rank.
- `princess_view` (her and the enemy's dict in every ranking) gains the profile inputs (`gunnery`, `heat_capacity`,
  `water_bonus_1`, `water_bonus_deep`, per-weapon `heat` / `cluster_size` / `per_missile`); the agent's observation
  (`to_obs_dict`) is unchanged. The round log is unchanged (no new field).
- Speed: `princess._order_keys` over the 849 compared open decisions (228,597 ranked paths), best of 3, two runs each,
  merged tree / branch: 1.414, 1.384 s / 1.450, 1.436 s (+3-4 %; the boost's profiles run only on zero-hex paths in
  water within contact range).

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py`: 133 passed. `tests/test_princess_hold.py`: 22 passed.
- All `tests/test_princess*.py` + reply tests + `test_pre_merge.py` + `test_passive_starts.py` +
  `test_opponent_epsilon.py`: 687 passed, 3 failed, the same 3 seeded pins that fail on the merged tree and on both
  parents (`test_pred_reply` `test_info_fields`, `test_block_is_perfect_predictor_block`;
  `test_reply::test_reply_matches_live_princess_sprinting`).
- Unit suite (`-n 6`): 3,991 passed, 51 failed; against the merged tree's run, new: the seeded floor above,
  `test_armor_overshoot::test_princess_view_carries_it` (the view's new keys; since fixed), the docs / tracking tests
  (the new files untracked at the time; since fixed) and `test_pathfind_ext::test_eval_fails_at_start_when_the_compiled_form_is_expected`
  (passes alone: it starts `eval.py`, a workstation job that queues for memory, while the suite and another agent's
  suite filled the budget; not touched by this branch).
- `tools/validation/game_hash.py check` (not re-recorded): `game_hashes.json` 320 of 320 games differ from the
  references (merged tree: 320), `game_hashes_long.json` 88 of 88 (merged: 88); the hold credit changes 69 of the 320
  and 17 of the 88 digests relative to the merged tree's. Compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` give the same
  DIFF lines. Parity gate: not run (assignment).
- `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

## Conclusion

Ported exactly: the hold credit, its quality and the water labels equal Java's on every stored path of Woodland,
Desert Mountain 2 and BattleForce 2, and with it every audited rank term of the open boards is in: her utility is Java's
on every open decision but the three T-079 ones, and her pick is Java's on all 849.

## Next steps

- T-470: one stored decision with a heat-limited unit holding in water, to pin the boost against Java.
- T-471: the BattleForce 2 Preta piloting rolls Java does not score.
- T-400 / T-350: re-measure the passive starts and drop the switches with T-208's re-collection.
