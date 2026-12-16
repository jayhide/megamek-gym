# Port of upstream Princess's closing incentive and square-up facing (T-214)

> **Bottom line** — *Princess closing incentive + square-up ported (T-214)* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim's Princess score upstream's closing incentive and square-up facing exactly as the new Java on the rank-term set?
> **A:** Yes: both terms + 4 inputs exact on 849 open + 221 BattleForce 2 decisions; utility exact on 159 (146 T-214-alone + 13 none). Her pick agrees on 462 of 849 (was 372). Old-Java sets replay without it.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t214-closing` (from master `6cb2c68`), megamek `39282d3e55` (dump: `rl-rank-term-dump` `3954a1b63b`)

## Hypothesis

The audit ([2026-12-16-upstream-princess-audit.md](2026-12-16-upstream-princess-audit.md)) and the rank-term set
([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)) say the closing incentive reads only
the path's distance and her max damage at range, both already exact, and square-up reads only the incentive: ported
as written, `closeRangeIncentive`, `facingMod` and their inputs go exact on every compared decision, and the 146
decisions whose only active cause is T-214 become utility-exact.

## Setup

Java (megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`):

| Piece | Java | Sim |
|---|---|---|
| Band 12, weight 1 | BasicPathRanker.java:127-128 | `princess._CLOSE_RANGE_BAND`, `_CLOSE_RANGE_INCENTIVE_WEIGHT` |
| `calculateCloseRangeIncentive`: 0 unless 1 ≤ d < 12; premium = (maxDmg@1 + melee) − maxDmg@ceil(d); proximity = (12 − d) / 11; premium × proximity × 1 when premium > 0 | BasicPathRanker.java:1122-1144; damage-at-range cache :262-280 | `princess.close_range_incentive` (same operation order; `_sum_weapon_damage` memoised in the decision's `mine` cache) |
| `estimatedMeleeDamage`: floor(weight / 5) for a Mek not prone with walk MP > 0, else 0 (the unit before the move) | BasicPathRanker.java:1156-1161 | `princess.estimated_melee_damage` (observation `tonnage`, `prone`, `mp_walk`), once per decision |
| Called on rankPath's `distToEnemy` (the path as listed, not the aggression term's 0 → 2), gated by no standoff role, damage output not ignored, not withdrawing (all true for her) | BasicPathRanker.java:2101, 2160-2166 | `score_move_parts` (`dist_to_enemy` before the 0 → 2) |
| Square-up: incentive > 0 and melee > 0 → face the closest enemy at distance ≥ 1 from the clipped end hex exactly (bias 0, tolerance 0); else the old rule | BasicPathRanker.java:2201-2227; FacingDiffCalculator.java:95-111; PathRanker.java:486-490 (`minDistance` 1) | `score_move_parts` facing block |
| Utility sum order: … − aggression + closeRangeIncentive − mutualSupport … − facing | BasicPathRanker.java:2256-2269 | `score_move_parts` `utility` |

Validation: `tests/test_princess_rank_terms.py` (no JVM; fixture `princess_rank_terms_open.json.gz`, 849 compared
decisions of Woodland / Desert Mountain 2): T-214's six fields moved from `PENDING("T-214")` to `MATCHES`; T-214
dropped from `utility`, her pick and `DEPENDS`. New `test_utility_by_cause_set`: per decision the active causes (a
pending cause where one of its fields mismatches, T-213 / T-330 / T-331 / T-332; a ported cause where Java's own value
shows it acting: T-214 where `closeRangeIncentive` ≠ 0), the cause-set counts pinned (the set entry's separability
table, reproduced exactly), utility exact on every decision whose causes are all ported and off on every other.

## Results

Per field, decisions mismatching / compared (moved | unmoved), before → after:

| Field | moved | unmoved |
|---|---|---|
| closeRangeIncentive | 415 → 0 / 445 | 389 → 0 / 404 |
| facingMod | 405 → 0 / 445 | 365 → 0 / 404 |
| rlClosePremium, rlCloseProximity | 442 → 0 / 445 | 394 → 0 / 404 |
| rlMelee, rlSquareUp | 445 → 0 / 445 | 404 → 0 / 404 |
| utility (still pending: T-213, T-330, T-331, T-332) | 433 → 301 / 445 (paths 21,079 → 10,773 of 21,820) | 403 → 389 / 404 (paths 20,356 → 14,581 of 21,802) |
| her pick among the sim's best keys | 477 → 387 of 849 differ | |

Utility exact on 159 decisions: all 146 whose only active cause was T-214, and the 13 with none; every decision with
a pending cause still differs. The other terms' statuses and residual checks are unchanged.

BattleForce 2 (water, a bridge; not in the open set): a second fixture collected for this port
(`princess_rank_terms_bf2.json.gz`, `tools/validation/princess_rank_terms.py collect` on megamek `rl-rank-term-dump`,
six units x 4 games, seeds 0-3, 256 decisions, 221 compared; `test_ported_term`): T-214's six fields exact on all 221
(121 moved / 100 unmoved, 10,563 paths). Other terms are not pinned there (the water hazard, T-334, differs on 23).

Her pick (Java's chosen path among the sim's best keys, `_paired` choice), with / without the closing incentive:
open set 462 / 372 of 849 agree; BattleForce 2 (games collected after the port was written) 142 / 109 of 221.

### Behaviour changes

- **Princess's path rank, every board**: + closing incentive within 11 hexes of the enemy (premium nearly always
  positive: the melee estimate alone is floor(weight / 5)), and exact square-up facing while it is > 0 (no armour bias,
  no tolerance). She closes harder and faces the enemy head-on more.
- **Everything that reads her moves**: the training opponent (`game_movement`), the reply oracle
  (`reply.predict_replies`: `princess_reply_channels` and its ghost / ablate diagnostics, values change as her replies
  do), the search oracle's rollouts, `opponent_epsilon`'s `rank_moves`. `known_reply_channels`,
  `predicted_reply_channels` (exchange at a given hex) and the reach block read no rank: their values change only
  through the games.
- **No other rule moves**; the score's other terms are unchanged term by term (test file, residual checks).

### Old-Java records (T-350)

`tests/sim_validation/pre_merge.py` gains a `closing` switch (`princess.close_range_incentive` → 0, hence no square-up;
on by default in `pre_merge_rules`, off with `closing=False` in `test_val_water_cover`'s control; `merged_closing`
restores it alone). Replayed under it: `princess_path_states` (`test_princess_candidates`, `test_princess_unmoved`),
`princess_herding_states` (`test_princess_herding`, `test_princess_unmoved`), `princess_longrange_states`,
`princess_tie_states`, `princess_hazard_states` (incl. `TestProneStartWaterRoll`), `princess_readiness_states`,
`princess_sprint_states`. Each file has `test_the_merged_closing_rule_differs`: under the merged rule the set does not
replay as pinned. `test_princess_unmoved::test_scoring_memos_change_nothing` runs under the merged rule (the new memos).
`passive_opponent_starts.json` was measured on the sim before the port: `test_passive_starts` reproduces it under the
old rank (143 / 119 games under the new one, one more each than stored); re-measure: T-400.

### Seeded sim pins moved (her moves changed, the games did)

`test_damage_timing` terminal seeds 39 / 137 → 37 / 74; `test_outcome_parity` legged Princess seed 120 → 257;
`test_terminal_reward` late endings 258 / 624 / 251 / 274 → 34 / 186 / 50 / 53 (first of each kind, seeds 0-1000);
`test_reply` sprint (5 of 39 → 1 of 31 on seeds 120-125; now 120-127, 3 of 37); `test_eval_seeding` stream pin
re-recorded; `test_melee_variants` search seeds 40 → 39; `test_pred_reply` immobile window 266-275 → 276-285, oracle
block 308 → 318 decisions, (307, 17) → (316, 27) valid / fell. Same rule checked in each.

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py`: 99 passed. All Princess test files +
  `test_pre_merge.py` + `test_opponent_epsilon.py`: 425 passed.
- Unit suite (`-n 6`): 3,904 passed, 28 failed, all in `tests/test_game_hash.py` (the reference digests; not
  re-recorded), plus one sim-status cell over 350 characters, fixed and re-run (`test_tracking_docs.py` passes).
- `tools/validation/game_hash.py check` (not re-recorded): `game_hashes.json` 300 of 320 games differ,
  `game_hashes_long.json` 83 of 88; compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` give the same digest in every game.
- `tools/validation/outcome_parity.py gate --workers 4` (Java references are the OLD Java, no closing incentive;
  not re-recorded): 25,000 sim games, 61 cells; 28 groups ok, MOVED 1, BRANCH 4, all cause T-214 against old-Java
  references (re-collect with T-208 / T-280):

  | Group | change (sim, points) |
  |---|---|
  | princess jenner woodland park6-5 | RL WIN −11.0, LOSS +11.2 (BRANCH) |
  | princess preta downtown | LOSS −7.2, DRAW +7.8, CAP +7.7 (BRANCH) |
  | princess trebuchet downtown | WIN −4.8, LOSS −6.2, DRAW +11.0, CAP +11.0 (BRANCH) |
  | princess urbanmech downtown | WIN −4.0, LOSS +6.5 (BRANCH) |
  | princess jenner battleforce2 park3-13 | WIN +6.0, LOSS −3.8 (MOVED) |

  Direction: no net shift in the scripted RL side's win rate against her (mean WIN move over the 20 Princess groups
  −0.6 points, LOSS −0.1); she wins more against a parked Jenner on Woodland and against the UrbanMech on Downtown,
  less against the parked Jenner on BattleForce 2, and Downtown Preta / Trebuchet games run to the round cap more
  often (draws +8 / +11). The 13 dual-bot groups (no Princess) stay ok.
- `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

### Speed

`princess._order_keys` over 400 decisions of the open set (96,169 ranked paths), best of 3: 0.58-0.62 s before,
0.63-0.66 s after (about +5 %, run-to-run noise ±5 %): one memoised range lookup and the facing branch per path.

## Conclusion

Ported exactly: every T-214 field equals Java's on Woodland, Desert Mountain 2 and BattleForce 2 (water, a bridge),
and the 146 T-214-alone decisions are utility-exact. On Downtown (buildings) the term is pinned only by its formula; it
reads distance and max damage at range and no terrain, so no building rule enters it.

## Next steps

- T-330 / T-331 / T-332 / T-213 port against the same set (`test_utility_by_cause_set`: add the cause to `PORTED`).
- T-350: the stored old-Java Princess sets replay under the `closing` switch until re-collected (T-208).
- T-400: re-measure `passive_opponent_starts.json` after the rank-term batch.
