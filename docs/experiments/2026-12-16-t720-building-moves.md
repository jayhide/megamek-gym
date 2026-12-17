# T-720: the RL legal-list moves around buildings, by checked cause

> **Bottom line** — *T-720: building moves of the RL list by checked cause* · kind `validation` · verdict `measured`
> **Q:** Why do 446 RL legal-list moves around Downtown buildings and 60 roof jumps differ between the sim and Java, move by move?
> **A:** Four sim errors, each checked move by move: floor rule 377 (T-008), weak building in Java's search 60 (T-234), rubble roll 9 (T-009), roof-jump start 60 (T-740). None fixed; T-741 proposes the fix.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym `t720-building-moves` (off master `7476de8`); megamek `6463b6e96d` (read only, no JVM run)

## Question and rule

`tests/test_java_corpus.py` pinned `M-building` (446 moves of the slice, "unverified") and `M-roof-jump` (60,
"unverified"). Assignment (T-720): give every move a confirmed cause -- a Java file:line and a check that predicts
exactly which moves differ -- or list it as unknown; split the pin by cause; size and propose fixes, port none.

Rule for a cause: a predicate on the move (its path, Java's record, the board) tags it, and switching the rule the
tag names in the sim makes exactly the tagged moves change, with nothing new.

## Groups

All 446 are sim-only or Java-only at the mask level (a (hex, facing) only one side offers), on City (Downtown),
from a unit on the street. By unit: Locust 437 (18 decisions), Trebuchet 8, Preta 1. By Java's verdict: 326 not
enumerated by Java, 62 dropped as a building collapse, 48 illegal (run-prohibited backward, MP classification,
cascade), 7 under the fall tolerance, 3 Java-only. Most Downtown buildings carry CF 40: only the Locust (20 t +
10 t margin) may use their roofs, which is why the residue is a Locust one. The 60 roof jumps: Jenner 48 (two
probes on a 2-level roof), UrbanMech 12 (an 11-level roof).

The first check: Java's own search with each step's elevation, already ported and exact for units inside a building
(`inside.rl_moves` / `jump_moves`, 2,660 inside probes), run for every start (`movement._is_inside` patched true).
It closes 437 of the 446 and all 60 roof jumps; the 21 states holding them become exact both ways, nothing new.
Then the rules one at a time.

## Causes

| Pin | Moves (slice) | Cause | Java | Check |
|---|---:|---|---|---|
| `M-building-floor` | 377 (374 sim-only, 3 Java-only) | A unit at elevation 0 entering a building hex: the destination altitude is the hex's floor, so roof-to-roof steps and turns on a roof more than 2 above the street are refused and a backward step onto a roof keeps the altitude. The default search puts the unit on every roof. T-008. | MoveStep.java:3932-3935 (floor), 3976-3991 (backward), 4120-4135 (up / down 2) | `floor_refused` (the sim's path step by step through `inside.step` / `turn_possible_at` at elevation 0) / `backward_onto_roof` for Java's path. Switching the floor rule off in Java's search brings back 376 of 377 (the last needs the weak-building rule too); with it off the check tags none. |
| `M-building-weak` | 60 | Java searches through a building the unit would collapse and drops the path afterwards (collapse filter), so the end state is gone; the sim refuses such buildings while searching (`unit_tonnage`, movement.py:2037) and keeps a path around. T-234's change. | RLBotClient.java:1862-1869 (no weight test in `LongestPathFinder`), :1776 (`willBuildingCollapse` after it) | Java's end-state verdict is `building_collapse`, the sim's path collapses nothing, every path Java's search keeps there collapses (`inside.rl_moves`, pre-filter). The sim's search without `unit_tonnage` closes 31; the other 29 need the floor rule too. |
| `M-building-rubble` | 9 | Paths through a hex that is rubble in Java's record (Trebuchet with a gyro hit, Preta): Java's success probability has the rubble roll, takes them under 0.3; the sim's has none. The comparator called them "building" because it reads the file's board. T-009. | Entity.java:9563-9592 (`checkRubbleMove`), SharedUtility.java:319 | The rubble roll (base piloting, +0) multiplied into a standing unit's path probability removes exactly these 9 (and 4 `M-variant` moves of the same states), nothing new. A prone start has no roll (`canFall()`, as the water roll). |
| `M-roof-jump-alt` | 60 | A jump from a roof starts in the sim at the building group's highest roof (`_bldg_roof`, movement.py:2985: 3 on a 2-level hex, 15 on the 11-level one), in Java at the entity's own elevation: the sim lands on, and past, roofs higher than jump MP allows. New: T-740. | MovePath.java:569-582 (jump building test), MoveStep.java:641-645 | The jump search started at the hex's own height closes exactly the 60 on the whole slice, nothing new. |

Nothing is left unknown: `M-building` and `M-roof-jump` stay in `corpus.MECHANISMS` as catch-alls without a pinned
total, so an unchecked move around a building fails the test. In `test_java_corpus_buildings.py`'s control (the
board file, no building state) the tags are not read: a cause checked on the wrong board is no cause.

T-008's line named the cause (floor rule); T-234 / T-245 the weak-building one (for rubble starts, branch
`t234-rubble-collapse`); T-009 the rubble roll. T-009 (collapse), T-156, T-387 and T-561 explain none of these
moves; T-561's measurement is this one.

## The whole Downtown corpus

`runs/java_corpus/6463b6e96d`, sets topup / skid / probe, 4,724 move states: every move of the two classes gets a
tag (none untagged), and Java's step search closes every floor, weak and roof-jump move (5,195).

| Cause | Moves | Decisions | Units | Played games (topup + skid) |
|---|---:|---:|---|---|
| floor rule | 2,521 | 142 | Locust (of 810 Locust decisions) | 97 decisions, 1,693 moves |
| weak building | 100 | 23 | Locust | 15 decisions, 40 moves |
| roof-jump start | 2,574 | 50 | Jenner 25, UrbanMech 25 | 4 Jenner decisions, 114 moves (the rest probes) |
| rubble roll | 9 | 2 | Trebuchet, Preta | 2 decisions |

Training on Downtown: the floor rule and the weak buildings change the Locust's action mask in 142 of the corpus's
810 Locust decisions there, probes included (the sim offers roof runs Java refuses and misses backward roof steps); the roof jumps matter for the
Jenner and UrbanMech once on a roof; the rubble roll changes the fall tolerance after a collapse. Boards without
buildings are untouched.

Also measured under the same patch, outside this pin: on the slice's 206 Downtown move states it closes `M-roof`
(124), 942 `M-path`, 1,449 `M-prob`, 336 `M-variant`, 147 `M-superset` and 26 `M-rubble` moves (68 -> 183 states
exact both ways) and adds 16 `M-rubble` probability differences (the rubble roll again). It costs 3.1 ms per
Downtown decision against 0.9 ms.

## Validation

`tests/test_java_corpus.py::TestBuildingCauses` (6 tests): the tag totals; Java's step search closes every floor,
weak and roof-jump tag (21 states, 497 moves, the states exact); the floor-rule switch (376 of 377 back, no tag
without the rule); the search without `unit_tonnage` (31 of 60); the rubble roll (exactly 9 + 4 untagged, nothing
new); the roof-jump start altitude (exactly 60 on every Downtown state, nothing new). The per-state record
(`java_corpus_expected.json`) re-pinned: only the class names of 23 states change, every count is the same.

Ran: the two corpus test files, `test_rl_list_legality.py`, the tracking-doc tests, ruff, the unit suite at `-n 3`.
Read only: the Java lines above. No JVM, no compile.

## Proposed fixes (none ported; the pathfinder's compiled twin and source fingerprint batch them)

1. **T-740, roof-jump start altitude** (60 slice / 2,574 corpus moves): `_enumerate_jump_moves` takes the start
   altitude from the unit's own elevation on a roof (the level + the hex's own height), not `_bldg_roof`; `max_alt`
   is computed in Python and passed to the compiled loop, so no C change, but movement.py is in the fingerprint.
   ~1-2 h with a re-pin. Check `_bldg_roof`'s other readers (Princess's jumps) at the same time.
2. **Rubble roll in the RL list's probability** (9 moves; part of T-009): the roll on a hex step into rubble for a
   standing unit, in the search's probability (Python and `_pathfind.c`, it decides `isBetterPath` ties and the
   0.3 filter), plus the roll at execution. ~3 h for the list with an equivalence test; T-009's execution side apart.
3. **T-741, Java's step search for every RL start on a board with buildings** (floor 377 + weak 60 + roof jump 60,
   and the `M-roof` / path / probability residue above): route `enumerate_moves` through `inside.rl_moves` /
   `jump_moves` when the board has buildings instead of porting the floor rule into `_pathfind.c` (T-008, 6-10 h)
   and re-merging T-234 (held on T-245's ties). Needs a sprint tier in `inside.rl_moves` (T-048) and the execution
   of a street start's move with its elevations (`game_movement._inside_move_steps` covers starts inside only),
   plus Princess's lists if they should follow. ~6-10 h; 3.5x the enumeration time on Downtown.

## Next steps

- T-740 and T-741 (above) in `docs/TODO.md`; T-741 supersedes the port route of T-008 and the RL part of T-234 if
  taken. A re-pin of `test_java_corpus.py` follows any of them (the pins go to 0 by name).
