# Port of upstream Princess's water estimates (T-334, T-351), on the merged terrain rank-term sets

> **Bottom line** — *Princess water estimates ported (T-334, T-351)* · kind `sim-port` · verdict `ported`
> **Q:** Does porting upstream's water-entry forgiveness and water hazard make the water set's fall and hazard terms Java's?
> **A:** Yes: success probability / fallMod off on 3 / 0 water decisions (was 155 / 132), hazard exact (140 / 113), utility 7 / 4 (207 / 176); BF2 open-set utility 31 → 7 (T-471, T-410).

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `port-t334-water` (merge `4cf6414` of `princess-integ` `db76f1e` + the terrain set `4ed9eb2`, then the port), megamek `39282d3e55`

## Hypothesis

On the merged tree (posture and hold credit in) the water set's `successProbability` / `fallMod` (155 / 132 decisions
off, moved / unmoved) and `damageExpectedPath` (140 / 113) are upstream's water rules the sim lacks: the water-entry
roll forgiven by max(0.30, 0.95 − 0.20 (depth − 1)) in the path success probability (`PathRanker.getMovePathSuccessProbability`,
read by `validatePaths` and `fallMod`), and the rewritten `waterHazard` (breach weight 1000 for head / CT only, 50
elsewhere; locations submerged only when prone weighted by the raw water-entry fall probability, jump table for a jump
landing; the stand-still path in water pays the certain breaches). Ported as Java writes them, all three terms become
`MATCHES` on the water set except decisions owned by other named lines (T-453's single PSR decision, T-452 / T-451 /
T-410 in the totals), the bravery / total / utility counts fall by the same decisions, the ranked set's `Java extra` /
`sim extra` on water shrink (the tolerance reads the forgiven probability), and the 25 BattleForce 2 open-set utility
mismatches owned by T-334 (23 hazard, 2 forgiveness) go to 0. Downtown's success probability stays T-454's apart from
pool entries.

Decision rule: a term is ported when its pin is `MATCHES` or its remaining count is owned by another line whose cause
is shown on the residual decisions; a residue with no owner gets a new T- line.

## Setup

Java: megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`. Measured: the three terrain sets
(`tests/test_princess_rank_terms_terrain.py`) and the BattleForce 2 open set (`tests/test_princess_rank_terms.py`,
`bf2`), every number below re-measured on the branch.

## Step 1: the merge (`4cf6414`)

`princess-integ` (posture T-330 and hold credit T-331 in) merged with the terrain sets `4ed9eb2`. The terrain replay
now scores each stored game under the posture the sim's resolver gives it (`replay_postures`, one game per start
cell), as the open module does. Every pin was re-measured; the table is in the merge commit's message. In short,
decisions off, moved / unmoved, before → after: water utility 351 / 284 → 207 / 176, her pick 245 → 9; Downtown
115 / 222, pick 151 → 40; sprint 177 / 136 → 1 / 1, pick 168 → 2. The posture and hold fields are exact except
Downtown's 1 posture decision and 6 replayed-window decisions: the set lacks rounds Java's resolver read (new **T-480**).

## Results

### Rules ported (Java: `megamek/src/megamek/client/bot/princess/`)

- Water-entry forgiveness: `PathRanker.java:80-90` (constants), `:576-626` (`getMovePathSuccessProbability`: a roll
  whose description contains "entering depth" gets `odds + (1 − odds) × max(0.30, 0.95 − 0.20 max(0, depth − 1))`).
  The same probability feeds `validatePaths`' tolerance (`:390`) and `fallMod` (`BasicPathRanker.java:1977`). A jump
  roll reads "jumping into depth" (`Entity.java:9675`) and is not forgiven. Sim: `princess_paths.water_entry_odds`,
  applied to her unit paths' product in path order (`_forgiven_water_psr`).
- Water hazard: `BasicPathRanker.java:3046-3153` (`waterHazard`). The certain breaches are the locations submerged in
  her pose (depth ≥ 2 or prone: every location; else the legs) without armor, in ascending order. Head / CT returns
  1000 at once, anything else adds 50 (`breachConsequence`, `:3194-3208`). On a moving path in depth 1 standing, each
  location submerged only when prone and without armor adds the fall probability × its weight (`:3134-3149`). The fall
  probability is `waterEntryFallProbability` (`:3219-3233`): 1 − oddsAbove(base piloting + `checkWaterMove`)/100,
  not forgiven, and the jump table on a jump (T-351: `movement.jump_water_psr_modifier`). The empty path in water pays
  its hex in her pose (`:2837-2850`). Sim: `princess_hazard.hex_hazard` / `standing_hazard` / `HazardContext.fall`;
  `princess_view` carries `piloting_target`.

### Rank-term sets, decisions mismatching (moved / unmoved), merged tree `4cf6414` → port `4fed6db`

| Set | Field | merged | port | owners left |
|---|---|---|---|---|
| water | successProbability / fallMod | 155 / 132 | 3 / 0 | T-453 (Preta s5 r5), T-481 (Locust on the bridge deck) |
| water | damageExpectedPath | 140 / 113 | 0 / 0 | MATCHES |
| water | damageExpectedTotal | 142 / 115 | 4 / 4 | T-452 / T-410, T-451 |
| water | braveryMod | 196 / 147 | 7 / 4 | the above |
| water | positionQuality | 5 / 1 | 1 / 1 | T-452 / T-451 |
| water | utility | 207 / 176 | 7 / 4 | the above |
| water | her pick differs | 9 | 4 | the above |
| water | ranked set (same / Java extra / sim extra / both) | 773 / 42 / 36 / 5 | 811 / 4 / 36 / 5 | |
| Downtown | successProbability / fallMod | 78 / 168 | 77 / 168 | T-454 |
| Downtown | damageExpectedPath | 48 / 48 | 40 / 32 | T-038 (buildings), T-453 (Locust s4 r6) |
| Downtown | damageExpectedTotal | 49 / 84 | 41 / 71 | T-038, T-213, T-451, T-453 |
| Downtown | braveryMod | 87 / 135 | 80 / 123 | the above + T-454 |
| Downtown | utility | 115 / 222 | 108 / 211 | the above + T-480 |
| Downtown | her pick / ranked set | 40 / 453, 95, 18, 156 | unchanged | |
| sprint | every field | | unchanged | |
| BF2 open set | successProbability / fallMod | 7 / 8 | 3 / 3 | T-471 (road rolls) |
| BF2 open set | damageExpectedPath | 12 / 11 | 0 / 0 | MATCHES (`T334_FIELDS` now pinned) |
| BF2 open set | utility (not pinned) | 31 | 7 | T-471 6, T-410 1 |

The 25 BattleForce 2 utility mismatches attributed to T-334 at the hold-credit port are gone. Downtown has no water
residue left. Long-range list on water (`test_long_range_list_terms`; that code is not touched here):
damageExpectedPath / damageExpectedTotal 8 → 0, braveryMod 9 → 1. successProbability / fallMod stay at 22 because
`princess_longrange._water_psr` does not forgive. Forgiving there, patched test-side only, gives 22 → 9, and the 9
are T-471 rolls (new **T-482**, for the agent on `port-longrange-dest`).

**T-471** is not explained by the port. The rolls are road / pavement rolls Java does not score (successProbability
1.0); they are not water rules, so the line stays open. It now also names 9 long-range water decisions.

### Old-Java records (`pre_merge` `water`, T-350)

The switch (on by default; `merged_water` / `merged_rules` undo it, `water=False` leaves it off) restores the base
rule: no forgiveness, 1000 for head / CT / right torso, the legs only standing in depth 1, no fall term, nothing for
the empty path. It is load-bearing for the hazard set (`TestAgainstJava`, `TestProneStartWaterRoll`), the readiness
ranks and the sprint water cells. Each has a `test_the_merged_water_rule_differs`. The hazard module's hand
`TestRules` now restate the merged rule, with new cases: the fall term, the jump table, standing still. The pond case
now turns: every path pays the same 50.

### Behaviour changes

- **Her path rank and her validated set, on water boards (BattleForce 2, Downtown):** wading costs her less. Each
  water entry's fall chance is forgiven by 95 % at depth 1, so fewer wading paths fall below the 0.75 tolerance and
  `fallMod` is smaller. The hazard no longer treats the right torso as deadly. In depth 1 she pays for locations that
  submerge only if she falls, weighted by the fall chance. She pays for standing still in water with bare legs, or
  lying in water with any bare location. Off water nothing changes: no dry-board game hash moves.
- **Everything that reads her moves:** the training opponent, the reply oracle and its diagnostics, the search
  oracle's rollouts, `opponent_epsilon`. The long-range list shares `path_hazard`, so its hazard changed; its success
  probability did not (T-482).
- `princess_view` gains `piloting_target` (the base piloting target). The agent's observation is unchanged.
- Game hashes (`tools/validation/game_hash.py check tests/data/game_hashes.json`, not re-recorded): 320 of 320 differ
  from the reference, as at the merge commit. The port changes 55 of the merge commit's digests, all on BattleForce 2
  or Downtown cells. Compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` give identical DIFF lines.
- Speed: `princess._order_keys` over the water set's 856 decisions, best of 3, two runs. Merged tree: 1.585 / 1.580 s
  on 224,643 paths. Port: 1.505 / 1.472 s on 224,778 paths. The forgiveness runs in candidate generation, not here.

### Gates

- `ruff check .`: clean. `tests/test_princess_rank_terms.py` + `tests/test_princess_rank_terms_terrain.py`: pass.
- All `tests/test_princess*.py` + `test_pre_merge.py` + `test_passive_starts.py` + reply tests (`test_reply`,
  `test_pred_reply`, `test_known_reply`): 936 passed, 3 failed. The 3 also fail on the merge commit (`test_pred_reply`
  `test_info_fields`, `test_block_is_perfect_predictor_block`; `test_reply::test_reply_matches_live_princess_sprinting`).
- Unit suite (`-n 6`), port / merge commit `4cf6414`: 4,258 passed, 48 failed / 4,244 passed, 47 failed. The one new
  failure was `test_tracking_docs` (index not yet regenerated; fixed). No seeded test is newly red and none newly passes.
  The 47 shared failures are the `test_game_hash` reference digests plus the merge's seeded pins (`test_terminal_reward`,
  `test_damage_timing`, `test_loss_anatomy`, `test_outcome_parity::test_a_legged_princess_plays_on`, `test_aux_head`,
  `test_eval_seeding`, `test_observation_order`, `test_unit_elevation`, the three reply tests).
- `game_hash.py check tests/data/game_hashes.json`: covered under Behaviour changes. Parity gate: not run (assignment).
- `tests/test_tracking_docs.py`, `tests/test_doc_consistency.py`: pass.

## Conclusion

Ported exactly. On the water set the success probability / fall term and the path hazard are Java's on every decision
except 3, each owned by a named single-decision line. Her utility is off on 7 / 4 decisions (was 207 / 176) and her
pick on 4 (was 9), all owned by T-452 / T-451 / T-410 / T-453 / T-481. The BattleForce 2 open set's T-334 residue is
gone; what is left there is T-471, a road rule.

## Next steps

- T-482: forgive water entries in her long-range list once `port-longrange-dest` lands (22 → 9 measured).
- T-471: the road rolls Java does not score (6 open-set decisions, 9 long-range water decisions).
- T-481: the Locust's rolls off the bridge deck.
- T-350: drop the `water` switch with T-208's re-collection.
