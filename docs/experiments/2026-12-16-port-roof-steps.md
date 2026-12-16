# Princess's Downtown enumeration: turns on a roof after backing onto it, jumps onto weak roofs (T-640, T-641)

> **Bottom line** — *Princess enumeration on Downtown: roof turns, weak-roof jumps* · kind `sim-port` · verdict `in-progress`
> **Q:** Which Java rules make the sim's backward pass back onto low roofs Java lacks (T-640) and its jump list miss Java's roof landings (T-641)?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym branch `t640-roof-steps` (from `t600-downtown-enum` `77b153f`), megamek `6463b6e96d` (read only)

## Diagnosis (measured before the prediction)

Measured on the P1 fixture (`tests/data/princess_path_states.json.gz`, new Java), the candidates replay
(`test_princess_candidates._sim_lists`), Downtown, 251 decisions; sim-only and Java-only paths per decision keyed as
the pin keys them (end hex, facing, MP, hexes, type, jump, prone).

**T-640, the backward pass.** With `java_bsteps` as it is: 445 sim-only backward-pass paths. Every one ends on a
building hex (a roof). 440 of them end at a facing other than the one they backed onto the roof with: the unit backed
onto the roof and then turned (178 one-hex paths, 159 two-hex, 84 three-hex, ...). The other 5 are Locust seed 2
rounds 5 and 29 (the RL Locust inside the building at (6, 11), T-521, and two board-edge paths). With the backward
building step off, Java holds 381 paths the sim lacks: the backward steps onto the roof without a turn after them.

The Java rule: a turn copies the previous step's `thisStepBackwards` (MoveStep.java:1031), so a turn after a backward
step is itself a backward step for `isMovementPossible`. For a unit that started its move at elevation 0 with climb mode
on, a building hex's destination altitude is its *floor* (MoveStep.java:3919-3932), while the source altitude is the
step's own elevation plus the hex level (`srcAlt`, :3919): on a roof, the roof. A backward step needs the two equal
(:3975-3988, no TacOps backward elevation change). So on a roof reached by a backward step no turn is possible (roof
height ≥ 1); the backward step onto it from the ground is (floor = ground level, the rule ported in T-454).

**T-641, the jump list.** Java's 2,928 jump paths the sim lacks (37 decisions: Jenner 20, UrbanMech 17) land on 488
(decision, hex) pairs, all building hexes, every one a building whose CF is below the unit's weight + 10: 201 / 126 / 106 / 19 Jenner
landings on 2- / 3- / 5- / 1-level buildings, 36 UrbanMech; none above the jump's altitude cap. The sim's jump list
(`movement._enumerate_jump_moves`) applies the RL list's collapse margin (`RLBotClient.willBuildingCollapse`,
RLBotClient.java:1776 / 1967) to every landing. Princess's enumerator does not: its jumps are
`ShortestPathFinder.newInstanceOfOneToAll` (PathEnumerator.java:369) filtered only by `isMoveLegal` and stacking
(:417); the collapse rule is `PathRanker.validatePaths` (PathRanker.java:384), after the enumeration, which the sim
already ports (`princess_paths.will_building_collapse`). The same margin drops the BattleForce 2 bridge (CF 40) from the
Jenner's jumps (35 t + 10): 12 BattleForce 2 Jenner decisions hold 6 Java-only jump paths each, all onto the bridge hex
(2, 6).

No Java search trace was taken: the `[rl-search]` trace covers the forward pass only, and the stored lists decide both
rules path by path (each cause is all of its paths but 5, and those 5 are owned).

## Hypothesis and counted prediction

Port, behind Princess's own enumeration only:

1. *T-640* (`java_bsteps`, pure-Python body and `_pathfind.c`): a path whose last hex step went backwards and that
   stands on a building hex (a roof) takes no turn.
2. *T-641* (a new `_enumerate_jump_moves` switch, passed by `princess_paths` only): no collapse margin on the landing
   hex (buildings and bridges); `validate_paths` keeps cutting them.

Predicted, from the stored data with each rule applied to the current lists (second-order effects of freed search nodes
not modelled; the counts may move by a few decisions):

| Pin (`test_princess_candidates`) | Now | Predicted |
|---|---|---|
| Downtown enumeration off (sim extra / Java extra / both) | 105 (56 / 22 / 27) | **18** (5 / 11 / 2) |
| Downtown causes: Java jump / Java ground / sim backward / sim forward | 37 / 13 / 80 / 6 | **0 / 13 / 2 / 6** |
| Downtown ranked set off | 24 | **19** (75 ranked sim-only roof-turn paths go) |
| BattleForce 2 enumeration off | 17 | **10** (7 Jenner decisions whose only gap is the bridge jump) |
| BattleForce 2 ranked set off | 3 | 3 (the bridge jumps are cut by the collapse rule) |

Rank-term Downtown set (`test_princess_rank_terms_terrain`): the ranked set's `sim extra` + `both` (21 + 23) fall,
`same` (666) rises; `Java path not a sim candidate` (15) unchanged (jumps are cut before ranking); utility (50 / 78) and
her pick (19) unchanged or lower. Woodland, Desert: no pin moves (no building; no bridge). The RL list: unchanged (no
flag reaches it). Seeded games: only cells on Downtown (both rules) and BattleForce 2 cells with a Jenner opponent
(the bridge jump) can move.

Decision rule: ported when the candidates pins land on the prediction (± 3 decisions each, every residue owned), no
other pin rises, compiled and pure-Python forms agree, and the RL list is identical before / after.

## Results

Pending.
