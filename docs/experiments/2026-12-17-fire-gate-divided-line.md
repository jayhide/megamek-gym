# The RL fire gate and Princess's line of sight on Java's side (T-079, T-007)

> **Bottom line** — *RL fire gate and Princess's line follow Java's line of sight* · kind `sim-port` · verdict `ported`
> **Q:** Do the RL unit's fire gates and Princess's line-of-sight reads follow Java on divided lines and for units off their hex surface?
> **A:** Yes: gate = `unit_fire_los`, her line takes Java's side. Java fixture on the Woodland flip pair and 3 rank-term decisions now exact; corpus: 469 gate flips, Java never fires there. Parity gate unmoved.

Date: 2026-12-17 · Status: concluded (no training)
Git: megamek-gym branch `t079-fire-gate` off master `892adbd`; megamek `6463b6e96d` (read only; two 1-JVM fixture games)

## Question

Since [2026-12-17-obs-divided-line-and-water-cover.md](2026-12-17-obs-divided-line-and-water-cover.md) the observation and
the `agent_target` mask take Java's side of a divided line. Three readers still took the standing table's either side:

- the RL unit's fire gates (`game_combat._find_closest_enemy_with_los`, the heuristic target, and the `agent_target`
  check in `_resolve_firing`). They also read standing heights for prone, wading or elevated units (T-007);
- Princess's moved-enemy fire estimate (`princess.score_move_parts`: `java_table_los` / `los_as_they_stand`);
- her move choice in the reply block (`reply.py:215`), which calls the same scorer.

On 10 standing flip pairs (Woodland 5, Grasslands 5) the agent was shown a line where its automatic fire was refused.
The question: what does Java read in each place, and does the sim follow it once ported?

## Prediction and decision rule

Written after the source reading, with the code change; no training arm.

- **Prediction:** each reader follows Java on every stored record that reaches it. Seeded games change only where a
  reader's value flips: standing flip pairs, and units off their surface. The gate's off-surface flips cost no shot,
  since the plan there was already empty.
- **Accepted if:**
  - every Java-pinned test is exact;
  - the parity gate moves no group;
  - each `game_hash` / `behaviour_diff` change is traced to one of those flips.

## Java's rules (megamek 6463b6e96d)

**(a) The RL unit's fire.** The RL client fires through Princess's fire control:

- `RLBotClient` calls `PrincessFiringStrategy.executeFiringTurn` (PrincessFiringStrategy.java:79-105), which calls
  `PrincessFireProxy.computeFiringActions` (PrincessFireProxy.java:107-133).
- That calls `FireControl.getBestFiringPlan(shooter, honor, game, ammo)` (FireControl.java:3341-3348). Its targets are
  `getTargetableEnemyEntities` (:3274-3299): every targetable enemy with `LosEffects.calculateLOS(game, shooter,
  entity).canSee()`, or every enemy when the shooter can fire indirectly (`entityCanIndirectFireMissile`, :3155-3175).
- `calculateLOS(game, attacker, target)` (LosEffects.java:478-499, 685-760) draws the line from the entities' own
  heights: the attacker's top at `attackHeight + getElevation() + level`, the target's at `relHeight() + level`. So
  a prone unit is a level lower, a wading or submerged unit is at its depth, and a unit on a deck or a roof is at
  that height. Divided lines go through `losDivided` (:1290-1466), which takes one side whole.
- A plan with expected damage 0 sends no attack (PrincessFireProxy.java:117-119).
- No roster unit carries an indirect-fire weapon (no LRM / MML / ATM in `unit.py`), so the indirect-fire branch
  never applies. With one enemy it would add an unseen enemy whose plan has no shot.

The gate is therefore Java's line at the units' heights. The sim's `firing.unit_fire_los` is that line: `compute_to_hit`
reads it, and it is pinned by the corpus's fire comparator and `tests/test_obs_cover_java.py`.

**(b) Princess's line-of-sight reads.**

- **Her fire plan** (`Princess.calculateFiringTurn`): the same `getBestFiringPlan`. The sim's `best_firing_plan`
  already reads `unit_fire_los` through `compute_to_hit`; she has no gate of her own in the sim (an unseen RL unit
  gives her an empty plan, and an empty plan never spots, `firing.spots_instead_of_firing`). No change.
- **Her path ranking, moved enemy** (`BasicPathRanker.evaluateMovedEnemy` -> `calculateDamagePotential` /
  `calculateMyDamagePotential`, :650-660, :759): `getCachedLos` (BasicPathRanker.java:623-638). This is the RL
  harness's `LosLookupTable.hasLos` short-circuit, then `calculateLOS(game, attacker, target, attackerPos,
  targetPos)` with the entities' current heights.
  - The table is `LosLookupTable.standingMekLos` (LosLookupTable.java:145-157): `calculateLos` on a standing mek on
    each hex's floor, so `losDivided`'s side.
  - **Changed:** the sim read the table's either side (`LosTable.has_los`) for dry pairs, `compute_los` on water
    pairs, and `los_only` (either side) off the surface.
- **Her unmoved-enemy estimate** (`evaluateUnmovedEnemy`, BasicPathRanker.java:324-383): no line of sight. It
  uses the closest point of the enemy's reachable area and `isInMyLoS`, the forward-arc hex lines. No change.
- **Her physical attacks** (`princess_physical`): `los.java_los` already. No change.
- **Her herding, heat map, `MoveToContact` and hazard:** no line-of-sight read.

## What changed

**RL fire gate** (`game_combat.CombatPhaseMixin._rl_can_see`): `firing.unit_fire_los(rl, opp)[0]`, read by both gates.
The building-board OR-branch (the table, or `unit_los` inside buildings) is gone: `unit_fire_los` covers it.

**Princess** (`princess.py`):

- `standing_table(los_table)`: the table's `los.JavaSideLos` view, the same view the observation reads.
- `java_table_los`:
  - dry pairs read `standing_table`;
  - water pairs on a divided line read `los.java_los` at the floor heights; straight lines keep `compute_los`.
- `los_as_they_stand`: on a divided line, `LosTable.fire_effects` at the units' heights. It keeps the water rules,
  as before.
- `score_move_parts`' standing shortcut reads `standing_table`.
- The unused `_max_damage_at_range` is removed.

## Stored Java records

**New fixture** `tests/data/fire_gate_flip_pair.json` (`tests/test_fire_gate_java.py`):

- Two dual-bot Java games (one JVM each; `opponentType rl`, `firingStrategy princess`), Locust and Trebuchet mirrors.
- Woodland, the units at (8,7) and (14,7), both standing still for two rounds: 6 firing reports and 4 stay-move
  `has_los`.
- Java sees (14,7) from (8,7) and fires, and does not see (8,7) from (14,7). The table's either side has no line either
  way.
- Gate, `unit_fire_los`, the whole fire plan (target, twist -1, weapons, order), the observation's view and Princess's
  table (`java_table_los`, `los_as_they_stand`) equal Java's on all of them.
- Before this branch the gate refused the (8,7) shots.

**Princess's rank terms** (`tests/test_princess_rank_terms.py`, open set):

- The three decisions pinned KNOWN T-079 are exact on every term and path: Woodland Locust seeds 5 / 6 round 2
  (her fire, `myAttackFiring`), Trebuchet seed 3 round 5 (the enemy's, `rlEnemyFire`).
- Utility exact on 849 decisions (846 before).
- New `test_divided_line_decisions`: with the table's either side (the old reading), each of the three has a kept path
  whose utility is off Java's.

**Other sets:**

- Herding (`tests/test_princess_herding.py`): her pick is rank-exact on all 410 compared decisions, 3 more than before
  (Locust 5/2, 6/2, Preta 104/4).
- Sprint set (`test_princess_rank_terms_terrain.py`): Locust 5/2 exact on `myAttackFiring` / `braveryMod` / `utility`.
  - Its CHOICE pin named T-079 for one of its two off picks. That was wrong: the same two picks are off with the old
    reading.
  - They are Trebuchet 2/3 (unmoved, T-451) and Preta 9/5. Preta 9/5's pick (8,5) is not in the sim's ranked list,
    and all its compared terms are exact (T-970).

**Princess's floor table on water pairs** (`java_table_los`; the raw corpus `runs/java_corpus/6463b6e96d/raw`, every
legal move's `has_los` from a destination to the enemy hex where either hex is water, before any building event):

- 10,697 distinct pairs: BattleForce 2 9,277 straight and 1,002 divided; Downtown 374 and 44.
- The new reading and the old one both equal Java on every pair. The divided-line change of the floor table moves no
  stored pair: it follows Java's rule where a pair would need it.

**The RL gate on the Java state corpus** (`runs/java_corpus/6463b6e96d/games`, 886 games, every firing report; a scratch
script):

| Board | firing reports | divided | off surface | old gate != new gate | of them, Java's line in the report |
|---|---|---|---|---|---|
| BattleForce 2 | 8,822 | 1,227 | 2,651 | 350 (4.0 %) | 24, all blocked |
| City (Downtown) | 3,367 | 400 | 1,072 | 60 (1.8 %) | 11, all blocked |
| Desert Mountain 2 | 3,189 | 375 | 187 | 24 (0.8 %) | 14, all blocked |
| Woodland | 3,360 | 359 | 286 | 13 (0.4 %) | 9, all blocked |
| Grasslands 32x17 | 3,270 | 397 | 237 | 22 (0.7 %) | 11, all blocked |

- Every disagreement has a unit off its hex surface (prone or in water) where the table had a line and Java has none.
- In none of them does Java fire. The old gate let the plan be made, and the plan was empty.
- No corpus record puts the RL unit on a standing flip pair: the new fixture is the only record of that case.
- The one record where Java fires and neither gate sees is Downtown `downtown_preta_preta_s0_3` round 19. Its line runs
  through (0,14), which collapsed in round 17. The slim corpus games carry no building events, so the script did not
  skip it. Not a discrepancy.

**T-007's sizing** (table vs rule share, from the table above): 0.4-4.0 % of RL firing phases per board, all in the
direction "the table sees, the rule does not".

In sim play (`game_hash`'s 40 default cells, 8 games each, its random policy; RL firing phases with a live enemy):

| Board | phases | table sees, rule not | of them divided | rule sees, table not |
|---|---|---|---|---|
| BattleForce 2 | 1,125 | 54 (4.8 %) | 2 | 0 |
| City (Downtown) | 1,166 | 15 (1.3 %) | 1 | 0 |
| Desert Mountain 2 | 877 | 6 (0.7 %) | 1 | 0 |
| Woodland | 1,041 | 1 (0.1 %) | 1 | 0 |
| Grasslands 32x17 | 1,002 | 16 (1.6 %) | 5 | 0 |

All of them have a unit off its hex surface. The 10 standing flip pairs are the only standing pairs where the table
and Java differ.

## Behaviour changes, all

1. **The RL unit's fire, standing flip pairs**: it now fires where Java does (from (8,7) at (14,7) and the other 9
   flip pairs). Dice, damage, heat and reward change there. No `game_hash` game reached one.
2. **The RL unit's fire, off-surface disagreements**: no shot either way. The round log's `rl_firing` is `{}` instead
   of an empty volley. The firing report's `rl_weapons` is no longer heat-filtered there (the filter marked every
   weapon unable; now they read impossible). The expected-damage reward is 0 either way.
3. **Elevated units (deck, roof)**: the gate can now see where the standing table does not. Java fires there
   (`tests/data/fire_gate_off_surface.json`, `roof`); none met in the corpus or the hash games.
4. **Princess's move choice**: her moved-enemy fire estimates on standing flip pairs, on divided water pairs (floor
   table) and on divided off-surface lines. This also changes the Princess-reply and predicted-reply blocks' Princess
   choice, which calls the same scorer.
5. **Observation, masks**: unchanged. The `agent_target` mask now agrees with the gate on standing pairs; under
   `obs_los_rule`, on the representative move.
6. **1 vs N, heuristic target**: `_find_closest_enemy_with_los` now passes over a closest enemy the table sees and the
   line at the units' heights does not, and targets the next visible one: the RL unit fires there where it fired
   nothing before. Java's proxy plans against every visible enemy and keeps the best plan (`getBestFiringPlan`), so
   the closest-enemy rule stays the sim's own (T-049).
7. **Firing report, no-shot phases**: with no visible target the report carries no `rl_target_entity_id` (read by
   `tools/analysis/expected_damage_probe.py`) and `rl_weapons` against the first opponent without the heat filter.
8. **Test pins moved with item 4**: `reply_digests.json` (`woodland`, `woodland-sprint`) re-recorded;
   `test_policy_inputs.py`'s Jenner Woodland case moved to episodes 8-15.

## Checks

Sim-rule checklist on the branch head `7b7eced` (code), against master's sim (`892adbd` = `b394471` in `megamek_gym/`):

- **Parity gate** (`outcome_parity.py gate --workers 3`, 61 cells, 27,200 sim games, 1,020 s): `GATE: no group moved`.
  No MOVED or BRANCH group. The accepted table is not re-recorded.
- **`game_hash.py check`**, not re-recorded (master's tree is IDENTICAL on both):
  - `game_hashes.json`: 27 of 320 games differ.
    - 25 are the gate class: `locust_bf2` 1004 / 1005, `locust_desert` 1004 / 1006, `locust_woodland` 1003,
      `jenner_bf2` 1001 / 1005, `jenner_grass` 1007, `treb_bf2` 1007, `hbk_bf2` 1002, `hbk_desert` 1007,
      `hbk_grass` 1001 / 1004, `urbie_bf2` 1003 / 1005, `urbie_downtown` 1007, `locust_grassew` 1005 / 1007,
      `jenner_bf2_jumpaction` 1000 / 1001 / 1006, `locust_bf2_sprint` 1002, `jenner_downtown_sprint` 1004,
      `jenner_bf2_reply` 1001 / 1005.
    - In each of the 25, replayed with the old and the new gate, actions, observations and rewards are identical. The
      round log's `rl_firing` of a no-shot phase is `{}` instead of an empty volley. Every gate flip there has a
      prone or wading unit, where the table sees and Java's line does not.
    - 2 are Princess's standing flip pairs: `treb_woodland` 1002 reads (8,7)/(14,7) and plays on differently (7 -> 5
      steps); `preta_woodland_reply` 1001 reads (5,7)/(15,7), (8,7)/(14,7), (10,5)/(4,5).
    - Each class was checked by reverting the other change: gate only 25 games, Princess only 2.
  - `game_hashes_long.json`: 6 of 88 differ, all of the gate class: `locust_bf2_long` 1003, `jenner_desert_long`
    1002, `jenner_bf2_jumpaction_long` 1007, `preta_grass_long` 1005, `urbie_downtown_rlphys_long` 1002,
    `preta_grass_rlphys_random_long` 1006.
  - Both references need re-recording at integration.
- **`behaviour_diff.py --base master --expect princess: --expect step:`** (`--megamek-dir /home/jhyde/projects/megamek`,
  1,083 states): `no unexpected change`. Only `step` changed: `log:rl_firing` in 7 states (a prone, wading or
  submerged unit; empty volley -> none). `moves`, `obs`, `reward`, `princess`, `fire`, `physical` and `psr` are
  unchanged: the grid holds no standing flip pair.
- **Tests:** the files above, `test_java_corpus.py`, `test_obs_cover_java.py`, `test_princess_los_state.py` and
  `test_validate_caches_los.py`: 556 passed. Unit suite (`-n 3`, 1,238 s): 4,866 passed, 9 failed.
  - Six failures are `test_game_hash.py` on the games listed above, whose references are not re-recorded.
  - Three were re-pinned after their cause was traced:
    - `test_reply_equivalence.py` `woodland` and `woodland-sprint`: re-recorded. Both are IDENTICAL with her old line.
    - `test_policy_inputs.py::test_round_trip_is_exact`: the Jenner Woodland episodes no longer hit a jump jet in
      her phase, and pass with her old line. The case moved to episodes 8-15, which do; every decision is exact.

## Speed

`game_hash.py time`, 8 games per cell, `--jobs 3`, master and branch interleaved twice, ms per env step. The machine
was loaded (load 11-14):

| Cell | master 1 | branch 1 | master 2 | branch 2 |
|---|---|---|---|---|
| locust_woodland | 29.1 | 33.1 | 37.1 | 37.0 |
| treb_woodland | 7.6 | 11.7 | 12.8 | 13.5 |
| preta_woodland_reply | 131.8 | 160.2 | 164.2 | 162.3 |
| urbie_downtown | 7.9 | 13.2 | 9.9 | 11.4 |
| hbk_downtown | 4.8 | 7.9 | 7.1 | 8.8 |
| jenner_downtown_sprint | 16.5 | 28.3 | 29.8 | 30.0 |

- The first master round ran on a quieter machine. Between rounds the same tree moved by 25-80 %, so these numbers
  cannot show a cost of a few percent.
- cProfile of the branch on five of those cells, 40 games, 25.9 s in all, measures the changed readers directly:
  - the gate (`_find_closest_enemy_with_los`, 1,480 calls): 0.18 %;
  - `standing_table`: 0.08 %;
  - `java_table_los`: 0.09 %;
  - `los_as_they_stand`: 0.51 %, as before apart from its divided branch.
- The `JavaSideLos` view's per-board build (`_overrides`) is shared with the observation, which already made it.
- So no measurable cost. No cache is needed beyond the view's own.

## Addendum: review follow-up (2026-12-17)

The review found three rules of the branch that no Java record pinned. Each now has one:

- **The gate off the hex surface** (`tests/data/fire_gate_off_surface.json`, three dual-bot Java hold games, units
  placed on the server; `tests/test_fire_gate_java.py`): a Locust on a Downtown roof ((1,7), height 3) and one in
  the street at (4,6), where the standing table has no line either way, fire at each other; a prone Locust at
  Woodland (1,5) and a standing one at (4,7), where the table sees both ways, do not. Gate and fire plan are Java's
  on all 9 reports. A gate at standing heights (Java's side) fails 6 of them. Java fires wherever the new gate does.
- **Princess's off-surface divided line** (`los_as_they_stand` -> `LosTable.fire_effects`): the same file's
  `prone_divided` game (Woodland, a prone Locust at (2,15), a standing one at (4,12), bearing 30): Java's
  `calculateLOS` at the prone height sees (it fires), either side's line does not. Her line equals Java's there;
  with the branch removed it fails. One of the 5 Woodland prone pairs where the two differ; no stored Princess
  decision reaches one.
- **The floor table on divided water pairs** (`java_table_los` -> `los.java_los`):
  `tests/data/water_divided_floor_los.json` holds Java's `has_los` of the 1,046 divided water pairs of the raw corpus
  (BattleForce 2 1,002, Downtown 44); the floor table equals it on all. On the supported boards the two sides never
  differ at floor heights (0 of 1,258 BattleForce 2 and 112 Downtown divided water pairs), so a synthetic Woodland
  with (14,7) turned into depth-1 water one level up (the stored flip pair's geometry) pins the side choice.

The `agent_target` mask still reads the observation's line, the gate the units' heights: with `obs_los_rule` off
they disagree off the hex surface (T-971).
