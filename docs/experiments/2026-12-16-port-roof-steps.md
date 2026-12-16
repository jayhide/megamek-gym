# Princess's Downtown enumeration: turns on a roof after backing onto it, jumps onto weak roofs (T-640, T-641)

> **Bottom line** — *Princess enumeration on Downtown: roof turns, weak-roof jumps* · kind `sim-port` · verdict `ported`
> **Q:** Which Java rules make the sim's backward pass back onto low roofs Java lacks (T-640) and its jump list miss Java's roof landings (T-641)?
> **A:** A turn copies the backward gear, so none on a roof backed onto; her jumps have no collapse margin. Downtown enumeration off 105 → 6 (predicted 18), ranked set 24 → 16; RL list unchanged.

Date: 2026-12-16 · Status: concluded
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

Port: `bda6138` (`movement._facing_bfs_deque` `turns_ok` and `_pathfind.c` the same; `_enumerate_jump_moves` /
`inside.jump_moves` `collapse_margin`, passed off by `princess_paths` alone; the compiled jump loop takes tonnage 0 as
no margin, unchanged). Game-hash references: `f1fb0ce`.

| Pin | Before | Predicted | After |
|---|---|---|---|
| Downtown enumeration off (sim extra / Java extra / both) | 105 (56 / 22 / 27) | 18 (5 / 11 / 2) | **6** (5 / 0 / 1) |
| Downtown causes: Java jump / Java ground / sim backward / sim forward | 37 / 13 / 80 / 6 | 0 / 13 / 2 / 6 | **0 / 1 / 1 / 6** |
| Downtown ranked set off | 24 | 19 | **16** (Locust s0 r12, s2 x 15: T-009 / T-642 / T-643), all with Java's enumeration |
| BattleForce 2 enumeration off | 17 | 10 | **10** |
| BattleForce 2 ranked set off | 3 | 3 | 3 |
| her pick first under the sim's keys, Downtown decisions compared | 112 | - | 117 |

The prediction was too cautious on Java's ground paths: freeing the nodes the roof turns held gives the sim Java's
1-hex walks into 2-level buildings (T-522's kept-path symptom: 13 → 0 decisions; the remaining Java ground path is
Hunchback s2 r16, T-643). Residues: Locust s2 r3-r7 (RL Locust inside the building at (6, 11), T-521; r5 also the one
backward-pass extra), Hunchback s2 r16 (T-643).

Rank-term Downtown set (`test_princess_rank_terms_terrain`), moved / unmoved decisions off: utility 50 / 78 → 50 / 56,
damageExpectedTotal 41 / 71 → 41 / 49, braveryMod 50 / 74 → 50 / 52, rlEnemyPhys 3 / 40 → 3 / 16, myAttackFiring
1 / 19 → 1 / 13, rlEnemyFire 1 / 10 → 1 / 9, positionQuality 8 / 22 → 8 / 17; her pick 19 → 16; kept Java paths not a sim
candidate 15 → 7 (all T-521: Locust s4 r6, s5 r6); ranked set same / both / Java extra / sim extra 666 / 23 / 13 / 21
→ 697 / 10 / 12 / 4; flank kick off Java's 40 → 16 (water set 3 → 2); long-range list terms braveryMod /
damageExpectedTotal / rlEnemyPhys 7 / 7 / 4 → 4 / 4 / 1. The unmoved gains are the RL unit's potential end positions
(her `candidate_paths` for it, T-451's cause on these decisions). Water set (BattleForce 2 Jenner): unmoved utility and
three terms 4 → 3. Nothing rose.

Other P1 files: `test_princess_longrange` Downtown `ok` decisions Hunchback 75 → 80, Jenner 1 → 33, Locust 6 → 46,
Preta 103 → 126, Trebuchet 72 → 94, UrbanMech 3 → 45, BattleForce 2 Jenner 24 → 36; decisions that now reach the set
check and differ are owned (Locust seed 2: a building fell, T-009; UrbanMech s3 r13 / r14 on the roof (2, 7): T-642;
Jenner s1 r5 / s3 r7: T-522); long-range ranks exact 137 → 152 of 144 → 164 (new: Locust s2 r11 T-009, s3 r9 / r10
paths onto the roof (13, 14) 0.67 off, T-038 by reading not verified, s3 r16 T-650). `test_princess_unmoved`
Downtown expected damage exact 104 → 105 (UrbanMech s1 r5, attributed to T-451, was this gap). `test_water_jump` /
`test_princess_tie_break`: her jumps are Java's on every water-jump decision, the RL list's jumps a subset.

Held pins of P2's files (not edited; all toward Java): `test_princess_los_state` exact 21,454 / 13,082 → 21,532 / 13,088,
off 462 → 465 (control); `test_princess_hazard` Downtown decisions with every rank exact 153 → 163 (BattleForce 2
136 → 137), the merged-rule counts Downtown (29, 210, 419 → 497), (97, 2818, 19622 → 19921), (81 → 91, 2751, 20675 →
20981), (146 → 156, 3008, 21724 → 22033), BattleForce 2 likewise +1 to +10; `test_princess_sprint` five cells
(`c1_dt_eng`, `c1_dt_park`, `c1_bf_eng`, `c1_bf_park`, `gyro_bf`): e.g. her pick first 26 → 84 and 59 → 107,
decision `unit paths` 23 → 18.

**RL list.** `enumerate_moves` of the RL unit and of the opponent, replayed on 2,019 pickled game states (35 cells x 4
seeds, every board and unit, recorded on `77b153f`): 760,341 RL moves, 0 decisions differ, compiled and pure-Python.

**Compiled = pure Python.** `-m exhaustive -n 4`: 84 passed, among them `test_building_steps_every_start` (every Downtown
/ BattleForce 2 start x facing x MP pair x forward / backward, with the new rule) and the new
`test_jumps_without_collapse_margin_every_start`. Game hashes: the same 76 / 33 games move in both forms and the
re-recorded references are identical in both.

**Seeded games.** Against `9fabf33`'s references (which the base checks IDENTICAL): 76 / 320 games moved, Downtown cells
(hbk 5, jenner 8, jenner sprint 8, locust 8, preta 7, treb 7, urbie 8, urbie rlphys 8) and the Jenner BattleForce 2 cells
(jenner_bf2 5, jumpaction 7, reply 5: her jumps onto the bridge); long 33 / 88 (hbk_downtown 4, jenner_bf2_jumpaction 6,
locust_downtown 8, urbie_downtown 8, urbie_downtown_rlphys 7). No other cell moved; no seeded trajectory test moved.

**Speed.** `candidate_paths` over the 251 Downtown decisions: 0.13-0.17 s both trees (machine under load), no
measurable change.

## Conclusion

Ported. Both causes were single Java rules: `thisStepBackwards` survives a turn, so on a roof reached backwards the
floor-altitude check forbids every turn; and Princess's enumerator has no collapse filter. The decision rule's band was
exceeded in the good direction (6, not 18) because the same port also gives back T-522's 1-hex building walks.

## Next steps

1. T-643 / T-521 (the 6 enumeration residues) and T-009 / T-642 (the 16 ranked sets).
2. T-650: Locust s3 r16's duplicate end state in Java's long-range list.
3. T-522 rescoped to the long-range decorations on building hexes.
4. Re-pin P2's held counts above when that branch lands.
