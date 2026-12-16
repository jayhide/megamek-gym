# To-hit on a divided line, and the game-ending round's declared shots (T-530, T-531, T-374)

> **Bottom line** — *Divided-line to-hit takes Java's side; last-round shots compared* · kind `sim-port` · verdict `ported`
> **Q:** Why is the sim's to-hit one above Java's against a jumped UrbanMech (T-530), and why do game-ending rounds leave 49 declared shots unchecked (T-531)?
> **A:** Not the jump: on a divided line Java takes one side's woods and cover together, the sim either side's cover (T-023; also T-374). Fire path ported. A Java terminal report makes all 49 shots compared.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `fix-t530-t531` off `val-coverage-floors` `f4e0576`; megamek branch
`rl-terminal-both-reports` off `rl-crit-slot-inject` (`4942d4e24f`), commit `feeff73c2e`

## Hypothesis

T-530 as filed: the sim's target-movement modifier for a target that jumped differs from the new
Java's (Java listed "target jumped" +1 and no "target moved" line). Expected: a jump of 1-2 hexes
earns +1 in Java and more in the sim. T-531: the game-ending round's second firing report is not
sent, not absent from Java.

## Setup

- Replays of the scan's pickled UrbanMech traces (seeds 1-24) through
  `fire_plan.validate_fire_plan_trace`, the sim's modifiers split per shot.
- Java source read at upstream `39282d3e55` and the pre-upstream fork `main-pre-upstream-1215`.
- Rules: exact comparison, no tolerance, no floor lowered, the observation left unchanged.

## Results

### The jump rule is already Java's

`Compute.getEarnedTargetMovementModifier` (Compute.java:3123-3203) passes `entity.delta_distance`
and `jumped` (`moved == MOVE_JUMP`, :3162-3166) to `getTargetMovementModifier(int, boolean,
boolean, Game)` (:3218-3266): 0-2 hexes nothing, 3-4 +1, 5-6 +2, 7-9 +3, 10-17 +4, then +1
"target jumped" (:3262-3263). `delta_distance` is the last step's distance
(MovePathHandler.java:1278), +1 per hex entered (MoveStep.java:585), so a jump of 1-2 hexes is +1
alone, 3-4 is +2. Unchanged from the pre-upstream fork. The sim's `target_movement_modifier`
gives the same (pinned in `tests/test_divided_line_cover.py`), and the validator reads Java's
`delta_distance`: the jumped target was a coincidence of the UrbanMech games (both jump every round).

### The cause: divided lines (T-023)

All three shots run along a hex boundary (Woodland (8,10)-(9,11) both ways, (7,6)->(4,11)): one
split hex is woods, the other a level-1 hex next to the target that gives it partial cover.
`LosEffects.losDivided` (LosEffects.java:1290-1466; same in the old fork) totals each side's split
hexes with `losModifiers().getValue()`, which counts the target's cover (+1 under Total Warfare,
:1176-1186), and takes the worse side whole (`lVal > rVal`, a tie going left only with left
attacker cover, :1450-1458). Java: heavy woods +2, no cover. The sim's table: worse woods (+2) and
either side's cover (+1). The full port `los.java_los` (written for buildings) already does it
right. The fire path now reads it on divided lines (`LosTable.fire_effects`,
`firing.unit_fire_los`: `compute_to_hit` and the hit table's partial cover).

| | before | after |
|---|---|---|
| UrbanMech traces 1-24, to-hit errors | 3 (seeds 18, 19), 1 plan mismatch | 0 |
| T-374 games (pooled Trebuchet seeds 6, 8, 15 rounds), to-hit errors | 10, 1 plan mismatch | 0 |
| `fire_plan_urbanmech_divided` (seed 19, pinned live) | 2 tests fail | pass |

T-374 ((9,8)->(6,13): light woods on one side, the target's cover on the other; Java takes the
cover side, +1, the sim added both) is the same cause: closed.

### Not changed: the observation (user decision)

The line table (`LosTable.effects` / `has_los` / `has_partial_cover`) feeds the observation's LOS
and partial-cover channels (and the Cover reward); `unit_los` / `partial_cover_plus` feed them
under `obs_los_rule`. Left as they were. If they followed Java, on standing-height ordered pairs:

| Board | pairs | LOS false -> true | cover true -> false | to-hit -1 (incl. both) |
|---|---|---|---|---|
| Woodland | 73,712 | 5 | 41 | 83 |
| BattleForce 2 | 73,712 | 0 | 4 | 7 |
| City (Downtown) | 57,962 | 0 | 3 | 14 |
| Desert Mountain 2 | 73,712 | 0 | 0 | 0 |
| Grasslands C | 295,392 | 5 | 97 | 163 |

The LOS flips include T-079's pair (Woodland (8,7)->(14,7): the fire path now has Java's line, the
table not). The ExpectedDamage reward reads the firing report's to-hit, so it follows the rule fix.

### T-531: the report was never sent

Dual-bot games share one socket; at game over the runner calls only `rlBot.notifyGameOver()`
(RLGameRunner.java:537-539, 732-734), whose terminal observation carries that client's unsent
report. The other client's report of the last phase (built and published in its
`calculateFiringTurn`) is never sent. Java change (`feeff73c2e`): `RLBotClient.setPartnerClient`,
and the terminal observation carries the partner's unsent report as `opponent_firing_report`. The
validator reads it for the declared shots.

| 25 pinned duels | checked | misses | unchecked | impossible |
|---|---|---|---|---|
| base Java (`4942d4e24f`), coverage-floors entry | 442 | 151 | 49 | - |
| with `opponent_firing_report` | 491 | 159 | 0 | 15 |

No new difference: all 49 shots equal Java's. The cap became `declared_unchecked == 0`. No re-pin.
The next line, hidden until now, failed: `psr_bare_trebuchet_b.declared_impossible == 2` (a prone
Trebuchet's second arm) reads 0 on the new Java's dice (seed 3 never re-pinned; it can only rise
with more reports). The pin moved, unchanged in form, to `psr_ct3_trebuchet_gyro` (round 8: the
left arm's two Medium Lasers). `telemetry_checked` 332 >= 253.

## Behaviour changes

- Game hashes (`game_hash.py check tests/data/game_hashes.json`, compiled pathfinder): 228 of
  320 games differ from the reference on the base `f4e0576` and on this branch, the same 228; 4
  of them differ between base and branch (`jenner_bf2_reply` seeds 1002, 1007,
  `preta_woodland_reply` 1001, 1007): the reply cells, whose oracle scores shots. Not
  re-recorded. No seeded sim-only test re-pinned; unit suite failures: the base's 27 (game-hash
  digests, `test_heat_capacity[Preta]`), no others.
- Shots against a jumped target: the rule did not change, so none moves (not counted).
- Java state corpus: 11 fire states re-pinned in-process under the test's pre-merge switches
  (18 divided-line to-hit residuals, 4 cover, 1 Java-only line, 1 plan gone; `F-divided`
  25 -> 2, `F-plan-follows` 48 -> 47, the merged fire-control set 42 -> 43 states, new sha). The
  comparator now reads the fire line (`unit_fire_los`). `java_corpus.py pin` itself records
  without those switches (T-553).
- `tools/analysis/obs_los_gap.py`: a "divided line" cause; on dry ground the observation's
  offensive cover now differs from the rule's at 7 destinations of the seed-3 Woodland decision
  (`test_obs_los_gap`, pinned exactly).

## Conclusion

T-530 was misattributed: the target-movement rule for jumps is Java's. The difference is T-023's
divided-line side choice, now ported for fire; T-374 is the same. The observation keeps the old
line until the user decides. T-531 is closed by sending the missing report, not by a cap.

## Next steps

1. User: switch the observation's line (table, `obs_los_rule`) to Java's side choice (T-023):
   a retrain-level observation change, numbers above.
2. Merge megamek `rl-terminal-both-reports` into the fork's bridge (T-552): the fire-exchange
   test needs it.
3. Read the game-ending round's two terminal reports for the replay state too, not only for the
   declared shots (T-551).
