# Units and buildings, step B3: moves out of a building

> **Bottom line** — *Buildings B3: moves out of a building* · kind `sim-port` · verdict `ported`
> **Q:** Does an exact port of Java's moves from inside a building reproduce Java's legal lists and executed moves?
> **A:** Ported, exact: all 2,660 inside probes, all 286 decisions inside and 21 executed exits on Java's dice. Left: the floor rule for a unit on the street stepping backward onto a roof.

Date: 2026-12-01 · Status: **concluded: ported; exact on every compared Java list and replay of a unit inside**; review fixes in the addendum (F1 clip, Princess's lists from inside 427 / 429 exact)
(game-hash and gate readings below; nothing re-recorded)
Git: megamek-gym branch `buildings-b3` from `buildings-b2` (`e33a724`): review follow-ups `63f322a`..`07017a6`, port
`fe8a436`, corpus re-pin `6cf0c0c`, the gate's crash fix `b706cef` (a tolerance, replaced on review by `9853b6b`: addendum), docs. Java read at megamek main `2514e5fd00` (read only). One Java investigation
with a logging build: megamek branch `rl-b3-jump-dump` (`44056e11dc`, a worktree; debug prints only, never on main).

Step **B3** of the [buildings and paved-boards scope](2026-11-29-buildings-and-paved-boards-scope.md) (row 9), after
[B2](2026-12-01-buildings-b2.md), whose RL list and Princess's paths offered a unit inside only the moves that stay in
its hex.

## Question

Does an exact port of Java's moves from inside a building -- the searches with each step's elevation, the jumps out,
the wall rolls and the collapse check at execution -- reproduce Java's lists and moves for a unit inside, on Java's
own records: the 32 decisions B2 left short, Java's inside probes, the executed exits?

## Review follow-ups of B2 (separate commits, before the port)

1. `63f322a` **Princess refuses any target inside a building.** `PhysicalCalculator.getBestPhysicalAttack0`
   (PhysicalCalculator.java:418-424) swaps in a `BuildingTarget` whenever `Compute.isInBuilding(game, to)`, wherever
   the attacker stands -- inside the same building too. `melee.select_best_physical` returns None for a target inside;
   `attacks_the_building_unported` flags it (the building attack itself stays B4 / B5). Test:
   `TestPhysicalIntoBuilding::test_princess_in_the_same_building_targets_the_building` (control: the target on the
   roof is attacked, no flag); the seeded control of the attack rule now switches both rules off.
2. `fb6e430` **`reply.predict_replies` reads the RL unit with its elevation** (`obs_with_elevation`, as
   `Game._opponent_moves`), and per destination the elevation its move leaves (`elevation.move_end_elevation`: the
   move's `end_elevation`, else the unit's own in its hex, else the hex's); `reply._ghost` seats a move's
   `end_elevation`. `TestReplyElevation` (fails on `e33a724`).
3. `ae1c018` **Princess's paths around the hex the RL unit left** see it as it stood there at round start
   (`Game._rl_moved_from_occupant`: its elevation and prone state), not the roof rule.
   `TestStackingLevels::test_paths_around_the_hex_the_rl_unit_left` (control: the roof rule refuses the hex).
4. `21ff4f6` **Compiled-vs-Python equivalence of `blocked_ok` / `force_block`**
   (`test_pathfind_ext.py::test_blocked_ok_and_force_block_match_the_python_body`): 360 random searches over every
   board (building hexes blocked, roof starts) and every Downtown roof pair the roof rule lets in, both verdicts
   checked to differ from the roof rule somewhere; a seeded control (the compiled call given `force_block=False`)
   fails.
5. `07017a6` **The gate prints exits and building attacks on separate lines** (`bldg_attacks_per_1000`).

## The rules ported (megamek `2514e5fd00`)

| Rule | Java | Sim |
|---|---|---|
| Java's RL list searches a unit inside like any other -- `LongestPathFinder` forward and backward, the jumps by `ShortestPathFinder` -- and each step compiles from the unit's elevation: `calcElevation(previous hex, hex, previous step's elevation, climb)` with branch C reading the entity's own elevation (a hex without a basement pops the next step onto the roof) | RLBotClient.java:1625-1821; MoveStep.java:605-650; Entity.java:2317-2480 | `inside.search` (Java's queue order, the step's elevation in every queue entry: two paths with different elevations compete for one node, as in Java), `inside.step` |
| Destination altitude of a building hex = its **floor** while the entity's own elevation is 0 in climb mode; up / down limit 2 on it; a backward step must keep it; a turn is a step in its hex (so no turn on a roof more than 2 up, none after a backward step that changed the altitude: the turn keeps `isThisStepBackwards`) | MoveStep.java:3170-3179, 3224-3236, 3333-3346 | `inside.step`, `turn_possible` |
| Climbing onto a building from outside or a lower one more than 2 levels: illegal, but searched (compile-time) | MoveStep.java:2544-2566 | the path's `illegal` flag |
| MP: 1 + terrain + change of absolute height + the type value (light 1 ... hardened 4) when the step ends below `BLDG_ELEV` | MoveStep.java:2770-3043 | `inside.step` |
| Success probability: the building roll (base + 0 / 1 / 2 / 5 by type + 1 ... 6 by hexes moved so far) for a step that ends below the hex's top; "moving backwards over an elevation change" (base roll); water entry; skid checks of a run | SharedUtility.java:194-600, :509-523, :533-548; Entity.java:8686-8858 | `inside.search`, `building_roll_target`, `best_paths` |
| Enemy in the hex: levels overlap with the step's elevation (`isEnemyIn`); the end: `stackingViolation` from the start hex | MoveStep.java:3478-3485, 801; Compute.java:552-680, 723-745 | `inside.step`, `end_stacking_ok` |
| RL list: backward pass to **run** MP with its run-prohibited (illegal) paths competing; a prone unit's searches from **GET_UP**; every path competes in `addWalkAndRunPaths`, illegal ones dropped afterwards | RLBotClient.java:1677, 1811-1821, 1833-1879, 1710-1730 | `inside.rl_moves` |
| Princess: backward pass to walk MP, a prone unit's from the empty prone path, the last path of each deque if legal; her prone turns; jumps (none while prone: START_JUMP alone) | PathEnumerator.java:286-313 | `inside.princess_moves`, `princess_paths._inside_paths` |
| Jumps: one path per node replaced only by a strictly better one (MP, then hexes); `performIllegalCheck` after the filter -- a step (a turn too) in a building taller than jump MP + own elevation + the level difference, a step off the shortest line -- illegal paths kept and read by the filter as ground steps (up / down 2); the first step may not enter the same building from below its roof | ShortestPathFinder.java:100-105; MovePathRelaxer.java:44-66; MovePath.java:477-511; MoveStep.java:3524-3541, 3620-3651 | `inside.jump_search`, `jump_moves` |
| Execution of a ground move from inside, per step in `MovePathHandler`'s order: elevation set, basement rolled on the ground in a building hex, skid check, water roll, backward elevation-change roll (failed: falls in the hex left from `lastElevation`), `passBuildingWall` on entering below the top (roll with the distance, damage ceil(CF / 10) on failure, CF - ceil(t / 10) always), the collapse check on a roof step (clearance 0), stop on a fall | MovePathHandler.java:2445-2474, 2547-2611, 2972-2987, 3460-3566, 3651-3658; TWGameManager.java:27565-27629, 27658-27672, 8990-9017, 24490-24531 | `game_movement._inside_move_steps`, `_pass_building_wall(distance)`, `game_psr.moving_fall_from` |
| Princess's long-range paths from inside (not Java-checked, B7) execute the same way, their elevations from the path | -- | `inside.path_elevations` |

The B2 flag `unported` on Princess's move out of a building is gone: **`exit_*_unported` is 0 by construction** (the
counter stays in `outcome_parity` / the gate for a later step).

**Found on the way (Java read and checked with a logging build):** why Java's prone Jenner jumps from inside only
straight ahead -- where the start hex's `BLDG_ELEV` exceeds jump MP + the entity's own elevation + the level
difference (review correction: not from every tall building). A turn in the start hex is a jump step in a building hex, and `MovePath.performIllegalCheck`
(MovePath.java:497-511) makes a jump step into a hex whose `BLDG_ELEV` > jump MP + the entity's elevation + its hex
level - the step hex's level illegal --
after the legality filter, so the illegal path stays in the search and then fails the filter as a ground step. The
logging build (`rl.debug.b3`: `MoveStep.compile`'s movement type before `performIllegalCheck`, the relax decisions
of `AbstractPathFinder.run`) showed the turn compiling to MOVE_JUMP and its continuations cascading, and the turned
paths at a tall roof never re-entering the queue.

## Validation (Java's lists and dice, no JVM)

- **Inside probes** (new fixture `tests/data/building_probe_states.json.gz`, `building_states.py probes --write` from
  `runs/java_corpus/4df46c5cb8/games/inside`): a pristine Jenner, Locust, Trebuchet and UrbanMech inside every one of
  Downtown's 133 building hexes, facing 3, standing and prone without a basement and above a one-deep one, prone in a
  collapsed basement: **2,660 probes, every list exact** -- each (end hex, facing, jump, MP, hexes moved) both ways,
  its success probability to 6 places, and a digest of every ground move's path (`TestInsideProbes`). B2 offered the
  stay / get-ups only; the first port of the search was exact on 470 of them, the rest closed rule by rule
  (jump-turn building test, Java's jump search with illegal paths, the floor rule for turns, the turn after a backward
  step, the RL backward pass to run MP, the RL prone search from GET_UP).
- **Decisions inside** (`tests/data/building_states.json.gz`): all **286 compared decisions exact** both ways in
  (end hex, facing, jump, MP, hexes moved) -- 254 stay-only, and the 32 B2 left short (25 prone, 7 standing) --
  (`TestInsideDecisions::test_legal_lists`); against the raw records also in success probability and path: 279 exact
  as lists, 7 equal as sets (Java lists the stay three times for a standing unit: the empty path and each pass's start
  node). Fixture fix: the reconstruction now takes off the jump jets a critical hit destroyed (`_rebuild`, as the
  state corpus's `jj_out`): a Jenner with 3 jump MP was offered 5.
- **Moves made inside, on Java's dice** (`test_moves_replayed_on_javas_dice`): 238 stays, 3 get-ups, **8 jumps out,
  11 walks / runs out, 4 skids after leaving** (2 singled out by their end, 2 where several candidate paths before the
  failed check replay Java's state) -- both units, elevations, every building hex, no die left; 23 with weapon fire
  and 2 continued turns left out (as B2). B2 left 21 of these out. No executed exit in the 157 games passes through
  another building hex (no wall roll in the records): the wall, the backward roll and its fall, the roof collapse
  check and the basement roll on entering are rule tests (`TestMovesThroughBuildings`, each with a control).
- **Seeded errors** (`TestInsideSeededErrors`, each fails on the probes): branch C off, the floor rule off, no type
  surcharge, the backward roll off, the RL backward pass capped at walk MP, the RL prone search from the prone start,
  the jump start-turn test off, the jump same-building rule off, illegal jump steps without the ground limit, turns on
  a high roof allowed; and a rule test of the distance modifier (no probe reaches 3 hexes inside: around a probed hex
  the basements are unrolled, so the second step inside pops onto a roof).
- **Java state corpus** (ce1c938d5f slice, `java_corpus.py pin`): 13 Downtown decisions inside move, all toward Java
  (6 now exact; shared variants 214,663 -> 216,222); `M-inside` 2,138 -> **662**, `M-path` 10,195 -> 10,229 (+34:
  variants of the remaining states now shared, on another path), lowered by hand. The 662 are in 7 decisions whose
  lists depend on building state the corpus does not keep (no basements, no CF: the comparator reads the board file);
  2 fit Java's list exactly with a one-deep basement under the unit, 1 (`skid/dt_locust_1:15`) is exact in the
  building fixture, which has Java's state. BACKLOG row.

Measured here: everything in this section.

## Game hash and gate

**Game hash** (`game_hash.py check`, both references as committed -- sim `dba7421` --, compiled and pure Python,
`MEGAMEK_CHECK_ELEVATION=stale`, tree `6cf0c0c`'s sim `fe8a436`): default **14 of 296** differ, long **6 of 64**,
the same lists in both forms -- the same games as B2's review tree (`b2/fix`); **BattleForce 2 and every open-board
cell IDENTICAL.** Against B2's digests 16 games have new ones: `locust_downtown` 1002, 1004; `preta_downtown` 1001,
1002, 1003, 1007; `treb_downtown` 1004; `hbk_downtown` 1000; `jenner_downtown_sprint` 1000, 1004; `hbk_downtown_long`
1001; `locust_downtown_long` 1000, 1001, 1002, 1004, 1005 (`locust_downtown` 1005, `jenner_downtown` 1002,
`jenner_downtown_sprint` 1001, 1002 unchanged). Attribution (the 16 games played on B2's and B3's trees, round logs compared, B3's
events logged; scratch `b3/s/attr.py`): in 5 the first differing round is a move out of a building (the RL unit walks
out in `locust_downtown_long` 1002 and `treb_downtown` 1004 and jumps out in `jenner_downtown_sprint` 1004; Princess
walks out in `preta_downtown` 1002 and 1007); in the other 11 a unit is inside a building during the game and its
list from there is the B3 search's -- the RL list, or the paths Princess computes for the RL unit inside (her
unmoved-enemy estimate, `candidate_end_states`), which now hold the moves out. No reference re-recorded.

**Gate** (`outcome_parity.py gate --workers 4`, compiled, 61 cells, 25,000 sim games, 426 s; tree `6cf0c0c`): the
first run had **2 crashed games** (`princess__locust_v_locust__citydowntown`, seeds 83 and 128): Princess's long-range
path from inside -- not the inside search's (B7) -- held a step the search refuses (from a 3-high roof the first step
rose onto, the floor 3 levels down), and the execution's MP looked the step up in the search's legality. Fixed (the
step is costed, `inside.step_cost`, not judged; `TestMovesThroughBuildings::test_a_path_the_search_would_refuse_is_executed`)
and that group re-run (`--only`, 2,400 games, same gaps to the decimal). **BattleForce 2 and Woodland groups
unchanged.** Exit 1: **5 BRANCH + 1 BRANCH (B -> B)**, all Downtown; against B2's review gate (`b2/fix/gate.txt`:
7 BRANCH + 1 MOVED) per group, gap = sim - Java:

| Group | B2 review | B3 | Cause |
|---|---|---|---|
| `dual__jenner_v_jenner__citydowntown` | BRANCH A -> B: DRAW **+10.3\***, CAP **+10.2\*** | **ok** (A): DRAW -1.8, CAP -2.5, WIN -1.7, LOSS +3.5 | **the Jenner overshoot is gone**: a Jenner inside jumps out as Java's does (`inside.jump_search`; 65 of its 74 locked hexes are not locked for a jump, the B2 entry) |
| `princess__jenner_v_jenner__citydowntown` | MOVED: WIN +3.0, LOSS -2.5 | **ok**: WIN -3.2, LOSS +3.7 (move +1.2 / -0.7) | same |
| `dual__locust_v_locust__citydowntown` | BRANCH A -> B: DRAW **+8.2\***, CAP **+8.8\***, WIN -4.1, LOSS -4.1 | BRANCH A -> B: DRAW **+6.5\***, CAP **+7.2\***, WIN -2.8, LOSS -3.8 | the Locust overshoot shrinks by 1.7 / 1.6 points (it walks and runs out now), **still flagged**. Candidates (unverified): fire at and from a unit inside drawn at the hex surface + 1 (B4: a unit inside is shot at, and shoots, as if standing on the street), the backward step onto a roof (BACKLOG row 'the floor rule'), Princess's building attacks (below) |
| `princess__locust_v_locust__citydowntown` | BRANCH B -> B: DRAW **+6.9\***, CAP **+8.0\***, LOSS **-5.8\*** | BRANCH B -> B: DRAW **+3.4\***, CAP **+4.5\***, LOSS -0.4 (LOSS no longer flagged) | toward Java by 3.5 / 3.5 / 5.4 points; DRAW / CAP still just over the flag bar (same candidates) |
| `princess__preta_v_preta__citydowntown` | BRANCH B -> A: WIN **+7.7\***, LOSS **-11.8\***, DRAW +4.2, CAP +4.7 | BRANCH B -> A: WIN +2.2, LOSS -6.8, DRAW +4.7, CAP +5.2 (nothing flagged) | toward Java on WIN / LOSS: the RL Preta inside a hardened building is not locked in (2 x 45 + 10 = 100 <= 120) and walks out where Princess cannot kick it (B2's F1 removed the kicks; Java's Princess attacks the building instead, not ported) |
| `dual__hunchback_v_hunchback__citydowntown` | BRANCH B -> A: DRAW -4.0, CAP -4.8 | BRANCH B -> A: DRAW -4.5, CAP -5.5 | same verdict; within 0.7 point |
| `dual__preta_v_preta__citydowntown` | BRANCH B -> A: WIN +7.2, LOSS -7.2, DRAW 0.0, CAP -0.5 | BRANCH B -> A: WIN +7.0, LOSS -5.7, DRAW -1.3, CAP -1.8 | same verdict; within 1.5 points |
| `dual__trebuchet_v_trebuchet__citydowntown` | BRANCH B -> A: DRAW -5.3, CAP -5.8 | BRANCH B -> A: DRAW -6.5, CAP -7.2 | same verdict; 1.2 / 1.4 points away from Java (the Trebuchet now leaves hardened buildings, 2 x 50 + 10 <= 120) |

The other Downtown groups within 1 point of B2's (`princess__hunchback`, `princess__trebuchet`), the UrbanMech groups
unchanged to the decimal (cause not read). The four "B -> A" verdicts are B2's, still against the accepted table (not re-recorded). The per-1000
lines (follow-up 5): moves out of a building without Java's rules **0** (the line is gone); Princess's attacks at the
building of the RL unit inside it, per 1000 games: Hunchback 221.7, Jenner 80, Locust 647.6, Preta 860, Trebuchet
256.7 (B2 printed exits + attacks together: 208 / 572 / 778 / 1,155 / 312).

## Suites

Unit suite at `-n 6` (tree `b706cef`, compiled pathfinder): **2,352 passed, 3 failed** -- the known
`test_passive_starts::TestMeasurement::test_data_file_reproduces_the_tool` and
`test_game_hash.py::test_games_match_the_reference[compiled|python-jenner_downtown_sprint]` (a Downtown cell; the
references are re-recorded with the Downtown batch at B8, not here). New tests: 23 in `test_buildings_inside.py`
(58 there in all), 1 in `test_pathfind_ext.py`, 1 in `test_parity_gate.py` (+25 in the three files); every new rule test and control fails
without its rule (the follow-ups checked on `e33a724`, the B3 controls by construction). The first run of the suite
on `fe8a436` also failed the 6 corpus slices whose states moved; re-pinned in `6cf0c0c`. Validation suite (JVM) not
run; the one Java run was the logging probe above (ports 46000-46009).

## Conclusion

A unit inside a building moves as Java moves it: the lists of the RL unit and of Princess's unit paths, the jumps out
and the execution of a move out are Java's on every compared Java record -- 2,660 inside probes in every variant,
probability and path, 286 decisions inside, 264 moves made inside on Java's dice with the 21 exits. What is left of
the buildings work is fire with a unit inside or on a roof (B4), the firing phase's collapses (B5), the roof residue
and Princess at buildings (B6 / B7), and, from this step, the floor rule for a unit on the street (below).

## Next steps (BACKLOG rows)

1. **The floor rule for a unit at elevation 0 in the default search**: a backward step from the street onto a roof
   is Java-legal with the backward elevation-change roll (423 Java legal moves in 119 of 3,199 street decisions of the
   raw Downtown games, all Java-only in the sim), and a unit on a roof more than 2 levels up cannot step onto another
   building hex or turn there. Needs a mirrored change of `_pathfind.c` (the roll's factor) and the execution of the
   roll and its fall.
2. **The RL list's prone search from GET_UP and backward pass to run MP in the default search** -- both needed for
   exactness inside; the default search uses Princess's seeding and caps the backward pass (path identity).
3. **Jumps as Java's one-path-per-node search with illegal paths competing** for every start (`M-jump-path`,
   `M-roof-jump`).
4. **Building state in the checked-in corpus slice** (the 662 `M-inside` left).

## Addendum: review fixes (2026-12-01)

Review verdict: mergeable once F1 is fixed. Commits `9853b6b` (F1), `d8b224d` (gate label, F4), docs. Java read at
megamek main `2514e5fd00` (read only, not recompiled); Java runs on ports 50000-50799 (scratch collectors, no megamek
change).

**F1 -- `b706cef` was a tolerance; replaced.** Java compiles a step `isMovementPossible` refuses to MOVE_ILLEGAL
(MoveStep.java:2640-2645; every later step cascades, :2648-2653), and Princess clips each long-range path at its first
illegal step (`prunedPath.clipToPossible()`, Princess.java:2992; MovePath.java:1130-1149): the refused step is never
executed. `b706cef` executed it and only costed it. Now:

- `princess_longrange.judged_from_inside`: a ground long-range path of a mek inside a building gets each step judged at
  the elevation Java compiles it to (`inside.possible_steps`: `path_elevations` + `inside.step`'s terrain side, turns by
  `inside.turn_possible_at`); a refused step and every step after it are illegal, so `clip_to_possible` cuts the path
  before it. The pruned path is what she ranks and moves (the ranker scores the clipped copy, as Java).
- Her decorations from inside come from the default search (not planned with the steps' elevations; B7). Java's
  `LongestPathFinder` never expands a refused step (`MovePathLegalityFilter`, MovePathLegalityFilter.java:55-95), so a
  decoration through one is left out (`decorate`).
- `_inside_move_steps` judges every step again (`inside.step`) and raises on a refused one: nothing executes a step
  Java refuses. Both rules are needed: with either one switched off the gate's crashed game (`princess__locust`
  `rl8-1_opp8-16`, seed 128) raises on the step from `(13, 10)` at elevation 12 into `(12, 10)`; with both on it
  plays out.
- Tests: `test_a_path_the_search_would_refuse_is_executed` (which pinned the wrong behaviour) is replaced by
  `test_a_long_range_path_is_clipped_before_a_refused_step` (clip at 1 of 2 steps, the pruned path ends on the first
  roof; control: unjudged, the clip keeps both steps and the execution refuses the second),
  `test_the_clip_is_the_floor_rule` (seeded error: the floor rule off changes the verdict; a unit on a roof keeps its
  path) and `test_decorations_through_a_refused_step_are_left_out` (control: unjudged, some are listed).

**Princess's lists from inside against Java (F2).** New collection: megamek main's `rl.debug.paths` dump
(`princess_path_states.py` machinery, scratch wrapper storing Java's building state of the round's observation),
Locust mirror on City (Downtown), the four gate start pairs, 100 games each (2 JVM timeouts retried). Of 1,328
decisions with her unit on a building hex, 429 have her inside in the observation of her own decision state (411
prone, 18 standing) and are compared as `tests/test_princess_candidates.py` does (her unit with Java's elevation,
the board with Java's CF / basements / rubble; paths onto the RL unit's hex compared apart, as the test takes them out
of Java's sets):

- **Enumerated set exact in 427 of 429**; the paths onto the RL unit's hex equal in 33 of the 35 decisions that have
  any. **Ranked set exact in 413**: 12 of the 16 others rank the long-range list (`MoveToContact`, B7: not compared).
- Not explained, 4 decisions (BACKLOG row 'Princess's lists from inside'): one where the sim's paths step onto the
  roof above the RL unit inside its building hex (7 paths over it, Java none: `isEnemyIn` / the RL unit's height
  there); two where `validatePaths` keeps 6 fewer of her paths than Java (enumeration exact); one
  `NoPathToDestination` decision where Java's list is her prone stay alone and the sim's 344 paths.
- Not checked in as a fixture (scratch `b3fix/f2/`, `f2_compare2.py`); the BACKLOG row proposes one.

**F6 -- the Locust Downtown gate groups.** New Java collection with a per-observation capture (both units' hex,
elevation, `in_building`, prone; the roll log's piloting rolls) of the four gate start pairs, 150 games per pair and
arm, against the sim's games of the same cells (300 per pair) with the same capture. Per game:

| | Princess arm Java | sim | dual arm Java | sim |
|---|---|---|---|---|
| games capped at 40 rounds | 10.5 % | 16.1 % | 16.0 % | 25.3 % |
| games with a unit inside at some decision | 32.5 % | 40.1 % | 37.5 % | 41.7 % |
| capped, given a unit was inside | 26.7 % | 31.4 % | 35.1 % | 48.9 % |
| capped, no unit ever inside | 2.7 % | 5.8 % | 4.5 % | 10.1 % |
| failed skid checks per game (RL / Princess-or-2nd) | 1.14 / 0.40 | 1.16 / 0.40 | 0.94 / 1.04 | 1.08 / 0.95 |
| share of failed skids that end inside a building | 24.2 % | 30.1 % (z +3.3) | 24.6 % | 25.4 % (z +0.5) |
| decision rounds, games not capped | 11.5 | 14.6 | 9.7 | 10.1 |
| inside rounds per capped game | 29.2 | 20.6 | 29.4 | 28.0 |

Reading: Java's capped games are lock-ins too (29 of ~40 rounds inside), so the lock-in is Java's; the sim has more of
it. In the Princess arm the sim's failed skids end inside a building more often (30.1 vs 24.2 %, z +3.3) with the same
number of skids per game, and its decided games last 3 rounds longer (14.6 vs 11.5); in the dual arm the skid share is
Java's (25.4 vs 24.6 %) and the excess is in how often a game with a unit inside ends capped (48.9 vs 35.1 %) and in
caps without any unit inside (10.1 vs 4.5 %). So the reviewer's chain (skid into a building -> collapse-filter
lock-in -> stand to the cap) is a real path in both backends, but the excess is not one cause: more skids into
buildings (Princess arm only), longer stays inside (dual), and caps on the street (both). Princess's building attacks
were ruled out as a cause by the reviewer's counterfactual (the group unchanged to the decimal). No rule changed
here; BACKLOG row 'Locust Downtown excess caps' with the checks that come next. Scratch: `b3fix/inside_{java,sim,report,more}.py`.

**F3 / F4 / speed.** BACKLOG: the corpus row now says the B3 re-pin added sim-only residual classes and only 3 of the 7
states are verified; new rows 'Java collection for the rules of moves from inside that only rule tests pin' (wall roll
at distance > 1 and its damage, the distance modifier, the backward elevation-change fall, the roof collapse check,
the basement roll on entering, `end_stacking_ok`; a scripted Java collection with walks through ground floors of
known basements and probes with the enemy adjacent to / inside the building) and 'Speed: mirror `inside.py` in
`_pathfind.c` before Downtown training' (Locust Downtown 6.0 -> 10.6 ms per step in the hash games, not a clean A/B).

**Corrections to the entry above.** `b706cef` was a tolerance (now replaced). Princess's building attacks are ruled
out as a Locust cause (the reviewer's counterfactual left the group unchanged to the decimal). The corpus re-pin
added sim-only residual classes, it did not only lower counts. The straight-ahead jumps from a tall building hold
only where the start hex's `BLDG_ELEV` > jump MP + own elevation + the level difference (corrected in place). The
gate's "port stops short" skid line counted skids into buildings, which are ported since B2: they now print on their
own line ("skids that end against a building (ported, B2)"); the stops-short line counts only the unported parts of
skids into units (none in this gate).

**Readings on `d8b224d`.** Game hash, both references, compiled and pure Python (`MEGAMEK_CHECK_ELEVATION=stale`):
default 14 of 296 differ, long 6 of 64, **the same games with the same digests as on `b46ba47`** in both forms;
BattleForce 2 and every open-board cell IDENTICAL. Parity gate (compiled, 61 cells, 25,000 games, 429 s, no crash):
exit 1, 6 BRANCH; against the `b46ba47` gate (entry above, tree `6cf0c0c` + the Locust re-run) **one group moved**:
`princess__locust_v_locust__citydowntown` WIN -3.0 -> -3.0, LOSS -0.4 -> -0.2, DRAW +3.4 -> +3.2, CAP +4.5 -> +4.3
(the long-range paths from inside now clipped where Java clips; the two formerly crashed games play out); every other
group identical to the decimal. Unit suite at `-n 5` (compiled): **2,355 passed, 3 failed** -- the known
`test_passive_starts` and the two `jenner_downtown_sprint` game-hash cases. Nothing re-recorded.

**Follow-ups of the re-review of `9853b6b` (verdict: merge).** Java read at megamek main `2514e5fd00` (read only).

- **(a) `find_path`'s judgment covered.** Replacing the `judged_from_inside` call in `find_path` with `pass`
  passed all of `test_buildings_inside.py` and `test_princess_longrange.py`. New:
  `test_find_path_from_inside_is_judged` (the row, enemy at (3, 2): `find_path` and `RoundPaths.long_paths` return
  the path up the row as `(True, False, False)`; without the judgment `(True, True, True)`) and
  `test_gate_seed_that_crashed_plays_out` (whole game `princess__locust_v_locust__citydowntown`, start pair
  `rl8-1_opp8-16`, seed 128: no move stopped; without the judgment the game stops a move from (13, 10) at elevation 12
  before (12, 10)). With the mutation both fail now (2 failed, 138 passed).
- **(b) `possible_steps` as Java's compile.** `inside.judge_steps` gives the first step `isMovementPossible` refuses
  and the first MOVE_ILLEGAL step, which includes `compileIllegal`'s climb check (MoveStep.java:2543-2565);
  `possible_steps` (the clip, `clipToPossible` cuts at any MOVE_ILLEGAL step) cuts at the second.
  `Compute.isEnemyIn` is applied with the real occupant: `RoundPaths` keeps the enemy occupant it was built with
  (`long_paths` takes the occupant for a hex found again; Java compiles the long-range path with the enemy where the
  list was found), through `find_path(enemy_occupant=)` to `judged_from_inside`. Decorations use the enemy now
  (`ranked_list` / `long_range_list` / `decorate` take `enemy_occupant`, the game passes `stacking_occupant` of the
  RL unit). They judge only the steps after the start path, which Java compiled already: they drop a path through a
  refused step and list a path through a climb-rejected step as illegal (Java's `LongestPathFinder` expands it, and
  `validatePaths` drops it). Rule tests: `test_possible_steps_cuts_on_compile_illegal` (street then a 3-high building:
  kept 1; 2-high: 2; `isMovementPossible` alone refuses neither) and `test_possible_steps_applies_is_enemy_in`
  (enemy inside the next hex cuts, on its roof does not; `judged_from_inside` passes occupants on). The reviewer said
  neither is reachable on current boards, and the hashes confirm it (below).
- **(c)** BACKLOG row 'B7 note: decorations from inside filtered after the search', under the B6 / B7 row. Filtering
  after `_decoration_search` can lose a legal path that a refused one beat at its node. The fix is to refuse those
  steps at expansion time.
- **(d) A refused step at execution: what Java does.** The server does not reject the path. `receiveMovement`
  (TWGameManager.java:3996-4032) checks only entity, phase and turn. `MovePathHandler` then compiles the submitted path
  **without clipping** (`md.compile(getGame(), entity, false)`, MovePathHandler.java:376-378: "Clipping could affect
  hidden units; illegal steps aren't processed"). `processSteps` **breaks at the first MOVE_ILLEGAL step**
  (:1512-1514), before it takes that step's position, facing, MP, move type or elevation (:2142-2145, 2445-2458).
  So the unit ends where the last legal step left it (`entity.setPosition(curPos)` etc., :469-474). Java's own clients
  never send such a path in the harness (the RL bot sends legal paths, and Princess clips, Princess.java:2992). It can
  occur there only when a kept list is compiled against a stale state. The sim now does the same: `_inside_move_steps`
  stops before a step `inside.step` refuses or flags illegal (a long-range move with step records is judged by
  `judge_steps`, giving exact facing and MP; without step records the MP are the hex steps' and the facing is the last
  hex step's, as a fall's record). It no longer raises. The move record carries `refused_step`, `outcome_parity`
  counts it (`refused_<side>`), and the gate fails the group as **REFUSED** (new failing verdict). In play this is a
  **guard, not a rule the sim relies on**: the searches never expand a refused step, and the long-range paths are
  clipped before one, so reaching it means a move was planned with other elevations than it is executed with. Still
  open: the execution judges steps with no occupants (as before; Java's server compile applies `Compute.isEnemyIn`
  with the enemy where it stands at execution). Tests: `test_execution_stops_before_a_refused_step` (no step records;
  both causes, with a control) and the reworked control of `test_a_long_range_path_is_clipped_before_a_refused_step`
  (step records: stops at (3, 5), facing 0, 3 MP); `test_parity_gate.py` (count, REFUSED verdict and line, the
  failing set).

**Readings on the follow-ups.** Game hash, both references, compiled and pure Python (`MEGAMEK_CHECK_ELEVATION=stale`,
`--jobs 5`): output **identical to `17dc8d3`'s** (the same 14 of 296 and 6 of 64 games differ from the references,
with the same digests) in both forms. `test_buildings_inside.py` + `test_princess_longrange.py` + `test_parity_gate.py`:
166 passed. Unit suite at `-n 5` (compiled): **2,361 passed, 4 failed**: the known `test_passive_starts` and the
two `jenner_downtown_sprint` game-hash cases. The fourth, `test_checkpoints::test_final_checkpoint_written_off_save_boundary`,
is an artifact of the run: its subprocess loads the main checkout's stale build while `MEGAMEK_EXPECT_COMPILED_PATHFIND`
is set. It passes without that variable (18 / 18). Nothing re-recorded; gate not re-run (no digest changed).

## Addendum 2026-12-15: Java's building state in the move comparator (T-016)

**Change (harness only).** `corpus.compare_moves` reads the record's building state where it has one
(`board_with_buildings`: Java's rubble hexes collapsed on a board snapshot, then CF / phase CF / basement / basement
collapse per differing hex, a bridge's CF); fixture move states carry it (`fixture_state`, `state_record`). The
`ce1c938d5f` slice of `tests/test_java_corpus.py` has none: its numbers do not move.

**Re-verification** on the `4df46c5cb8` corpus (`runs/java_corpus/4df46c5cb8`, 466 games, 16,492 move states compared;
`java_corpus.py compare` + `report`, measured this session):

| mechanism | board file | Java's building state |
|---|---|---|
| M-inside | 64,975 in 735 states | **0** |
| move states with the unit inside, variant-exact both ways | 2,264 of 2,947 | 2,946 (the other: M-pilot-out) |
| M-rubble | 775 in 6 states | 76 in 6 |
| M-building | 3,287 | 2,723 |
| M-path / M-variant | 46,633 / 9,762 | 44,760 / 9,565 |
| M-prob | 33,029 | 33,570 (+541: variants now shared, through Java's rubble) |

So the attribution of the B3 re-pin holds where it can be checked: with Java's building state no inside residue is
left. The 7 `M-inside` states of the `ce1c938d5f` slice themselves cannot be re-checked (that collection keeps no
building state); their 633 stay, now labelled verified. New fixture `tests/data/java_corpus_building_states.json.gz`
(`java_corpus.py slice-buildings`: the 58 played move states, sets `topup` / `skid`, whose comparison the building
state changes; the other 715 are the inside probes `test_buildings_inside.py` already pins with Java's state), test
`tests/test_java_corpus_buildings.py`: both comparisons pinned (M-inside 3,290 → 0; variant-exact 3 → 48 of 58).
What is left there: every success-probability difference (596) is a path through a hex that is rubble in Java, the
sim higher (no rubble roll, T-009), and two sim-only variants of a Preta standing on rubble that Java refuses as a
building collapse (TODO.md T-234). T-016 deleted.

## Addendum 2026-12-15: paths through weak buildings (T-234)

**Question.** The sim offered moves from a Preta standing on rubble that Java refuses as a building collapse
(`topup/downtown_preta_hbk_s2_3`, observations 34 and 37: `(0,16)` facing 2 at 8 MP and facing 3 at 7 MP, 2 hexes,
via `(1,15)`). What is Java's rule?

**Java's rule.** Nothing particular to rubble. None of the start `(1,14)`, `(1,15)` or `(0,16)` is a building, so
Java's path for these variants (same MP, same hexes) is the one through the building `(0,15)` (CF 15, below the
Preta's 40 t + 10). `RLBotClient.enumerateLegalMoves` takes one path per end state and tier from
`LongestPathFinder` (`addWalkAndRunPaths` / `isBetterPath`, RLBotClient.java:1849-1928). That search has two
filters, MP length and `MovePathLegalityFilter` (LongestPathFinder.java:87-93), and neither has a weight rule
(`MoveStep.isMovementPossible` reads no CF). So a path into a building or bridge too weak for the unit is searched
like any other path, and it can win a node's tie. `willBuildingCollapse` (RLBotClient.java:1743, 1934-1967) runs
only after the choice and drops the end state's variant with it. Java's pre-filter list confirms this: every
variant into `(0,15)` it enumerates carries the verdict `building_collapse`, none `illegal`. Until now the sim's
RL-list searches refused such a step (`unit_tonnage` = tonnage + 10 > CF, `movement._step_target`). The node then
kept the path around the building, and the collapse filter had nothing to drop.

**Change.** The RL list's searches (standing, prone, sprint tiers; forward and backward) no longer pass
`unit_tonnage`. The parameter stays in `_facing_bfs_deque` / the compiled form (no game caller; the equivalence tests
use it). Princess's searches never had it. Jumps are unchanged: a jump is judged at its landing hex only, and the
jump enumerator's landing check gives the same list.

**Measured** (this session, megamek-gym `45d7dae` against the change, Java records `4df46c5cb8`):

| | before | after |
|---|---|---|
| fixture of 58 building-state move states: variant-exact both ways | 48 | 53 |
| same: sim-only variants Java refuses as `building_collapse` | 7 (5 states) | 2 |
| corpus topup + skid (6,942 move states): sim-only variants | 16,236 | 12,411 |
| same: Java-only variants | 15,914 | 16,633 |
| same: sim-only labelled `building_collapse` (variant / end state) | 1,888 / 507 | 839 / 1 |
| same: path differences on shared variants | 69,544 | 48,604 |
| same: states variant-exact / mask-exact | 5,230 / 6,134 | 5,464 / 6,246 |
| same: sim-only / Java-only (hex, facing), Downtown | 2,564 / 3,950 | 2,263 / 3,962 |
| same: sim-only / Java-only (hex, facing), BattleForce 2 | 4,132 / 6,073 | 3,913 / 6,076 |
| `ce1c938d5f` slice mechanisms (M-path / M-prob / M-variant / M-superset / M-roof / M-building / M-java-only) | 9,831 / 2,256 / 1,033 / 608 / 55 / 470 / 22 | 8,913 / 1,361 / 700 / 478 / 0 / 443 / 38 |
| roof decisions (`TestStructureMass`, 355): exact, sim-only, Java-only (hex, facing) | 288, 334, 230 | 344, 34, 0 |

**What is left (TODO.md T-245).** In 851 of the 877 Java-only variants that the change adds, the sim's unfiltered
list has the same variant, but its path crosses a weak building and is dropped, where Java's path does not cross
one. The 839 remaining sim-only `building_collapse` variants are the reverse case. Both are ties at a node that is
reached through a building: the Java-order search's queue is Java's only when it queues what Java queues (the
roof path identity of T-028, now also on weak roofs). One case is pinned on the fixture each way
(`COLLAPSE_SIM_ONLY`). 26 further new Java-only variants have no sim counterpart at all (25 on BattleForce 2); the
queue shifts again where the bridge deck is weak.

**Test.** `tests/test_java_corpus_buildings.py::TestWeakBuildings`:
- Java's verdict on the two variants is `building_collapse`, and `(0,15)` is the only building around them.
- The sim offers neither variant, and exactly 2 collapse-refused variants remain on the fixture.
- Seeded control: the old weight rule put back into the searches restores all 7.

The pinned totals of `test_java_corpus.py`, `test_java_corpus_buildings.py` and `test_legal_list_fixes.py` are
re-recorded. They all move toward Java except M-java-only, which rises by 16 on the slice (+16 above). Why no
stored-record test caught it: the corpus test recorded the two variants as M-rubble (a unit on rubble) and labelled
them `T-234`. Nothing compared the sim's pre-filter set with Java's (`pre` holds Java's verdicts on paths the sim
never searched).

**Gates (this session, tree `5a2faef`, compiled pathfinder).**
- Whole-game parity gate (`outcome_parity.py gate --workers 4`, 61 cells, 25,000 sim games): **no group moved**, no
  sim errors.
- Game hash, nothing re-recorded: 75 of 320 games differ from `tests/data/game_hashes.json`, in the Downtown and
  BattleForce 2 cells only (a different RL list changes the policy's draws); 21 of 88 differ from
  `game_hashes_long.json` (hbk_downtown, jenner_bf2_jumpaction, locust_downtown). Master `45d7dae` is identical to
  the short reference.
- Unit suite (`-n 6`, compiled): 3,541 passed, 5 failed. Four are the game-hash cases above (`jenner_downtown_sprint`,
  `hbk_downtown_long`, both forms), not re-recorded. The fifth, `test_pred_reply.py::TestOracleHex`, pins counts of
  random BattleForce 2 games, whose trajectories changed through the weak bridge: re-pinned (293 -> 277 decisions;
  290 / 32 -> 274 / 31 valid / fell).

**Integration.** Integrated with the other two 2026-12-15 sim branches on `sim-integ-1215b` (T-011 ammunition explosions, T-232 / T-233 Princess cache order and climb-off landings, T-234 weak buildings in the RL search; tree `7ad3b60`, sim `a51d051`): parity gate (`--workers 6`, 61 cells, 25,000 games) **no group moved**; game-hash references re-recorded there, 95 / 320 and 25 / 88 games differing from the T-011 references before recording (BattleForce 2 and Downtown cells, plus `locust_grassew` seed 1002, a digest-only change from the `psr_raw` key on Princess's cached-probability copies); `test_pred_reply.py::TestOracleHex` re-pinned to 290 decisions, 290 valid / 28 with a fall (new trajectories from seed 98, the RL list's path through the BattleForce 2 water). The TODO line this addendum opened is T-245 (renumbered from T-243, which T-011 took).
