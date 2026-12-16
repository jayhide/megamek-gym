# Port: Princess's deterministic path tie-break (upstream `RankedPath` creation order)

> **Bottom line** — *Princess tie-break: earliest path in Java's list order wins* · kind `sim-port` · verdict `ported`
> **Q:** Does the sim pick Java's path in every full tie once the tie goes to the first path of her list, and are seeded live-Princess games now reproducible?
> **A:** Yes: Java's ties follow her list (1,159 of 1,159); jump lists ported to Java's order; Java's path in 356 of 357 full ties (master 94 wrong). Seeded live games: 7 of 8 repeat.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `f35b93b` (branch `port-tiebreak`), megamek `39282d3e55` (main, unchanged)

## Hypothesis

Upstream `RankedPath.compareTo` ends with `Long.compare(other.creationId, creationId)` (RankedPath.java:98-125):
among paths tied on rank, hexes moved and expected damage, the one ranked first wins. `PathRanker.rankPaths` ranks
`validPaths` in one sequential loop (PathRanker.java:196-205) and `validatePaths` keeps the input order
(:323-417), so the winner is the first tied path of the list handed to the ranker. Predictions, decided before
porting:

1. On the new Java, `[rl-paths-ranked]` lists every group of full ties in `[rl-paths-in]` order (a check of the
   reading; a single exception refutes it).
2. The sim's candidate list (`princess_paths.candidate_paths`) is already in Java's order for the unit paths (forward
   pass, backward pass in `HashMap` order, prone paths, jumps) on boards without water / buildings; if the jumps or
   the long-range list are not, that order is what has to be ported.
3. With the tie going to the first path of the sim's list, the sim picks Java's path in every decision whose top tie
   is the same set in both rankers (prediction: all of them, against roughly chance before the port).
4. Seeded games against the live Princess repeat exactly, except where a full tie falls among `PathDecorator`'s
   decorations: `decorateGroundPath` collects them in a `HashSet<MovePath>` whose hash reads `MoveStep` identity
   hashes, so their order changes from JVM to JVM.

Decision rule: the port is accepted when (3) holds on every jointly-tied decision of the collection; a decision that
fails is either fixed (list order) or listed with a measured cause.

## Setup

- Java oracle: `../megamek` main `39282d3e55` (upstream `1ead294a6b` + bridge), stock `rl.debug.paths` dump
  (`[rl-paths-in]` = the list in order, `[rl-paths-ranked]` = the `TreeSet` in order with rank and expected damage).
  No Java change was needed.
- Collection: `tools/validation/princess_path_states.py` (scripted RL policy of `outcome_parity.py` against the real
  Princess), raw files keep the list order.

- Collection (measured, this entry): Woodland 724 decisions (6 units x 10 games) and Desert Mountain 2 574
  decisions (6 units x 6 games), all seven sim units between them; plus 11 probe decisions not in the fixture.
- Fixture: `tests/data/princess_tie_order_states.json.gz` (1,298 decisions, 143 kB), built from the raw files by
  `tools/validation/princess_tie_states.py --order`: per decision the units, a digest of her list in order and of
  the same paths sorted, Java's first full tie (packed paths, Java order) with its expected damage, Java's best,
  whether every tie group follows the list.
- Tests: `tests/test_princess_tie_break.py` `TestJavaTieOrder` (new), `TestGameWiring` (rewritten), `TestOneLeg`
  (deterministic now). Ties are compared on order only: the sim's rank terms differ from the new Java's in every
  tied decision (upstream rank changes, T-214 / T-330..T-334, other work), so the pick test hands the sim's list
  Java's keys per path and asks which path of Java's top tie the sim takes.

## Results

All numbers measured on this branch unless marked.

1. **Java's rule** (prediction 1, confirmed): in all 1,159 decisions whose ranked paths are all in the list handed
   in, every full-tie group of the `TreeSet` follows list order (`test_java_ties_follow_her_list`).
2. **List order** (prediction 2, partly refuted: the jumps were not in Java's order).
   - Master `f35b93b`: the sim's list differed from Java's order in 336 of 1,014 rebuilt unit-list decisions whose
     path set is Java's (Jenner and UrbanMech jump lists; the ground lists as now).
   - Ported: `princess_paths.java_jump_order` sorts the jump paths by Java's `ShortestPathFinder` map order: the
     search in `java.util.PriorityQueue` order (`movement._java_pq_push` / `_pq_pop`), nodes accepted at first
     pop, neighbours right / left / forward as `NextStepsAdjacencyMap`, the altitude cap, and an off-line rule read
     from the bridge's `[rl-jump-imp-blocked]` lines: a step that ends nearer the start than its MP compiles
     `MOVE_ILLEGAL` (MovePath.java:557-565, every later step too) and is then held to the ground rule's elevation
     change (2 up, 2 down) instead of the altitude cap; then `HashMap` iteration order (`_java_node_order`).
   - Now: 962 of 1,014 in Java's order. Woodland 606 of 608 (two ground lists, Hunchback 6/2 and Trebuchet 9/6,
     swap two paths of one bucket: T-380); Desert Mountain 2 356 of 406, the 50 others jump lists of the Jenner (7)
     and UrbanMech (43) on steep relief (T-381). 50 further decisions have a different path set (Desert 47: T-382; Woodland 3)
     and are left out of the order test.
3. **Ties** (prediction 3): 357 decisions with a full tie at the top, sets equal and the top tie in the sim's
   ranked list; 171 of them between distinct paths (the rest: one path listed twice).
   - Master: first-of-list (order alone) wrong in 16; the stand-in through the game wrong in 94.
   - Now: Java's path in 356 of 357; the miss is Desert UrbanMech 5/6, a jump-order case (T-381).
   - Long-range lists (probe only, `lr_probe`): where the sim ranks the long list and its multiset is Java's,
     first-of-list 28/28 Woodland and 2/2 Desert, the stand-in 26/28 (24 of the 28 ties of one end state). Not in a
     test: the decorations come from a `HashSet` of identity-hashed steps (T-383).
4. **Reproducibility** (prediction 4): a seeded single-bot game against the live Princess (Woodland,
   `outcome_parity`'s scripted RL policy, `--rng-seed`) run twice: 7 of 8 identical (Hunchback, Jenner, Locust,
   Trebuchet x seeds 3, 11); Locust seed 11 diverged at round 7 (40 vs 24 steps). Cause not read; consistent with
   the decoration `HashSet`. CLAUDE.md and `coverage.py` text: T-384.
5. **The old-Java fixtures**: `TestJavaTieBreak` (old Java, identity-hash ties) checks the deterministic keys only
   and passes unchanged; nothing else stored depends on the old tie rule.

### Behaviour changes

- Princess's full ties go to the first path of her list in every game (was: a uniform pick keyed by
  `Game.princess_tie_seed`). Seeded sim games change wherever she met a full tie.
- `Game.princess_tie_seed`, `Game.princess_tie_break`, `princess.TieBreak`, `princess.tie_break_key`, the
  `tie_break=` parameter of `select_move` / `rank_moves` and `princess_longrange._number_copies` are removed. It was a
  `Game` attribute, never a config key: no YAML or checkpoint reads it. `MegaMekSimEnv.seed_streams` no longer
  derives it.
- Her jump paths come in Java's order (the set unchanged), so `rank_moves` / `opponent_move_top_k` orders and the
  reply oracle change with it.
- Cost: `candidate_paths` +2.1 ms on a cold jump search (Jenner, Woodland, 20 starts: 2.10 -> 4.20 ms), +0.18 ms
  warm; the memo is shared by all snapshots of a pristine board and capped at 256 start states (~70 kB each).
  `bench_sim.py`, Jenner mirror Woodland, 80 games: 81.1 steps/s master, 80.4 branch; RSS after 80 games 62.5 /
  71.2 MB. Ground units unchanged. A rank call itself loses the tie hash (not separately timed).
- Tests whose seeded games moved, re-pinned test-side (no rule changed): `test_damage_timing` terminal seeds 39 / 137
  -> 83 / 78; `test_terminal_reward` late endings (rescanned 0-1499: 498, 1448, 50, 435); `test_melee_variants`
  search window 40 -> 50; `test_pred_reply` immobile window 266 -> 176 and counts 308 -> 282, 307/17 -> 280/20;
  `test_reply` sprint counts (39, 5) -> (34, 2); `test_eval_seeding` `STREAM_PIN`; `test_outcome_parity` legged seed
  120 -> 156; `test_buildings_inside` `_row` puts the opponent back on its start hex (reset let it move first onto
  the hex the test steps into); `test_rl_physical` finds the round just played by number (the opponents had opened
  the next one); `test_obs_los_rule` ghost test gives odd seeds a destroyed gyro (able to stand she now always
  stands, so no prone reply was left to check); `test_unit_elevation.assert_seated` excepts a unit inside a building,
  as the module's own checker does (a skid into a building reached in these games for the first time);
  `test_passive_starts` reproduces the data file under `pre_tie_port.old_tie_rule` (the file was measured with the
  stand-in, T-385).

### Gates

- `outcome_parity.py gate --workers 4` (61 cells, 25,000 sim games): `GATE: no group moved`; master's one MOVED
  group, `princess__jenner_v_jenner__battleforce2__park3-13`, is back within the band (move +3.5 WIN).
- `game_hash.py check` (references not re-recorded): 306 of 312 games differ in 39 of 40 default cells and 83 of 88
  long games, the same games in the compiled and the `MEGAMEK_PURE_PYTHON_PATHFIND=1` forms. The 40th cell,
  `preta_desert_rlphys_random`, stops at seed 1007 in both forms: its random policy finds no legal action after
  the RL unit's stand-up retry walked onto Princess's hex (an old bug newly reached, T-386). With the former rule
  switched back in (`pre_tie_port.old_tie_rule`, also the jump order): every long game and 304 of 320 default games
  IDENTICAL, all 40 cells run; the 16 left are the two reply-oracle cells, whose oracle the switch does not cover.
  So the games moved by the tie rule and nothing else.
- Unit suite (`-n 6`): 3,786 passed, 30 failed: 29 in `test_game_hash.py` (the reference, not re-recorded, and
  the T-386 cell) and the known `test_heat_capacity[Preta]` (T-291, fixed on master after `f35b93b`).
- `ruff check .` clean; live `test_val_leg_loss.py` (docstring touched): 6 passed, `test_damage_roll_target` fails
  on master too.

### Review fixes

- Jump search depth `getJumpMP()` (PathEnumerator.java:345-353), the jump and its cap `getJumpMPWithTerrain`:
  differs only in depth-1 water with a jet outside the torsos (none supported). HashMap order: the early resize is
  mirrored; a treeified bin is counted, not mirrored (T-388: 84 of 93,213 orders in the default `game_hash`
  games; since ported, below). Jump-order memo of a collapsed board on the board. Inside-building jump order: T-387. T-386 fixed (the
  walk after a get-up retry enters no opponent hex, MoveStep.java:4250-4257).
- Gates after them: list order 962 / 1,014 and ties 356 / 357 unchanged; `game_hash.py check` 314 of 320 default
  games (all 40 cells run) and 83 of 88 long games differ, the same games in both pathfinder forms; parity gate:
  no group moved.
- Tree bins (T-388): `movement._java_hashmap_tree_order` / `_pathfind.c` `java_hashmap_tree_order` simulate
  OpenJDK 21's `HashMap` with `TreeNode` bins whenever a bin treeifies; checked against a real JDK 21 `HashMap`
  (`tools/validation/HashMapOrder.java`) on 50 real treeified node sets of the `game_hash` games and 296 synthetic
  sets (`tests/test_hashmap_order.py`): before, 1 real and 255 synthetic sets differed; after, none. Of the 84
  default and 31 long-game treeified calls, 1 changed order (two neighbours swapped); no game digest moved
  (314 / 320 and 83 / 88 differ from the reference as before, both forms alike); list order and ties unchanged.
  `CoordsWithFacing` is not `Comparable`: equal hash codes in a tree bin would fall to identity hashes, which no
  supported board can produce (refused with an error).

## Conclusion

Upstream's tie rule is the list order, confirmed on 1,159 Java decisions. With the jump lists ported to Java's
order the sim takes Java's path in 356 of 357 full ties (master: 16 wrong by order, 94 by the stand-in), and the
seed-keyed stand-in is gone. What remains is list order on steep relief (T-381), one Woodland bucket swap pair
(T-380) and the long-range decorations, which Java itself does not order reproducibly (T-383).

## Next steps

1. T-381: the Desert jump lists (read one UrbanMech decision's block lines against the sim's search).
2. T-384: read the Locust 11 divergence; reword CLAUDE.md's stochastic note and `coverage.py`.
3. T-380, T-382, T-383 as listed in `docs/TODO.md`.
