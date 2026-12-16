# Re-collection P1: Princess path, herding, long-range and water-jump sets on upstream Java

> **Bottom line** — *P1: path / herding / long-range / water-jump sets on upstream Java* · kind `validation` · verdict `measured`
> **Q:** Do the sim's Princess candidates, herding, unmoved estimate, long-range list and water-jump rule match upstream Java's stored decisions, no switch?
> **A:** Mostly. 1,408 / 1,864 / 1,510 / 24 new decisions; every residual is pinned to a TODO owner (T-601..T-605, T-640..T-643 new). The old tie set (718) is deleted. The six tests no longer import a switch.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `recollect-p1` (on master `964d125`); Java data from megamek `3954a1b63b` /
`39282d3e55` (raw collections `runs/princess_paths/rankterms-3954a1b63b`), water jump live on `6463b6e96d`

## What changed

T-208 / T-350 package P1. These Java sets still described the old fork:

- `tests/data/princess_path_states.json.gz`
- `princess_herding_states`
- `princess_longrange_states`
- `princess_water_jump_states`
- `princess_tie_states`

Six tests replayed them under `tests/sim_validation/pre_merge.py`'s switches. Those tests now compare the merged
sim against upstream Java:

- `test_princess_candidates.py`
- `test_princess_herding.py`
- `test_princess_unmoved.py`
- `test_princess_longrange.py`
- `test_princess_tie_break.py`
- `test_water_jump.py`

Comparisons are exact. Every mismatch is pinned by decision to a TODO owner. No sim code changed.

| Set | Source | Decisions before → after |
|---|---|---|
| path states | raw rebuild: rank-term collections, Woodland / Desert Mountain 2 (5 games a cell), BattleForce 2 mid / Downtown (3 games) | 727 → 1,408 |
| herding | raw rebuild, `--slim`: Woodland / Desert, `3954a1b63b` + `39282d3e55` (seeds +100) | 2,212 → 1,864 |
| long-range | raw rebuild, full heat-map history: four boards, 5 games a cell | 1,199 → 1,510 |
| water jump | live, Downtown Jenner / UrbanMech from (7,8) and (7,7), 3 rounds, leased ports | 23 → 24 |
| tie (old Java) | deleted | 718 → 0 |

### Tool changes (`tools/validation/princess_path_states.py`)

- `--compact RAW@N` shifts a file's seeds.
- Compaction keeps the round's building state (`bstate`) and the posture record.
- Upstream renamed the herding score to `mutualSupportMod`, so its herding dump logs NaN. Herding now comes from that rank term.
- With no `--port`, the collector leases a workstation port block.

### Test-side changes

- The units are rebuilt as the rank-term replay rebuilds them (`test_princess_rank_terms._rebuilt`).
- Her posture is replayed per game (`replay_postures`).
- The long-range test rebuilds her enemy heat map's hot spots from the end-phase records. It does this through `test_princess_rank_terms_terrain.end_phases_of`, a split of `_end_phases` that changes no behaviour.
- It decides as `Game._opponent_moves` does, with `contact_paths`.

## Results (pins before → after)

- **Candidates.** Java's pick is first in 691 decisions (was 435): Woodland 276, Desert 218, Downtown 112, BattleForce 85. Max weapon range matches on 1,319 decisions. Pinned residuals:
  - 7 Desert Jenner sim-only jump decisions (T-054).
  - 2 Woodland lists found again (T-602).
  - 17 decisions at the BattleForce 2 bridge, 3 of them in the ranked set (T-601).
  - Downtown enumeration: 52 decisions with sim-only paths, 22 with Java-only paths, 41 with both; the ranked set differs on 25 (T-600).
- **Herding.** Choice exact in 407 decisions (old 756, with 42 off). Three are off, all T-079 (Woodland Locust 5,2 / 6,2 and Preta 104,4). The posture is DEFEND in 191 of the compared decisions. Maps, weights, morale, anchors, the per-path herding score and whole-game chains are re-pinned on the new counts.
- **Unmoved estimate.**
  - Herding set: ranks and expected damage exact in 784 of 785 decisions (old 821 of 821). The off one is Desert Jenner 102,4 (T-390). Pick first in 783.
  - Four-board expected damage: 672 decisions (old 379). 11 Downtown decisions are off (T-451).
  - 8 Engaged decisions have stored paths that are not sim candidates: the candidate gaps above.
- **Long-range.**
  - Search: exact on all 207 compared of the 225 logged (destinations from the rebuilt hot spots). Lists: 172 compared; order, clipped path and similar paths exact.
  - Decorations differ on 9 lists: T-522 for 7 Downtown buildings, T-601 for 1 bridge, T-604 for 1 open hex.
  - End to end: 22 decisions with equal unit paths differ, pinned to T-338 / T-521 / T-601 / T-451 / T-604.
  - Ranks: 137 of 144 decisions exact (old 172 of 175). Two are bad: BF2 Locust 3,3 pick (T-604) and Downtown Preta 0,8 (T-451).
  - Switch trigger: holds on all 1,510 decisions. Damage at range 1 is off on 2 (T-605).
- **Water jump.**
  - Depth-2 lists are exact.
  - Jump paths are Java's, except Java's collapse jumps. Java ranks one such set (Jenner s3 r2 into (6,2)), owned by T-338.
  - One decision is skipped as stale.

## Coverage lost with the tie set

The old set held 718 Woodland decisions (Jenner 491, Hunchback 227) on old megamek `041b16ef6c`. It came from stock logging (`[rl-princess-top]`), not the debug dump, and recorded the move Java executed (from the firing report). Lost with it:

- Java's executed move (end, facing, mode, MP, `delta_distance`) checked against the sim's validated candidates, on 698 of 710 standing decisions.
- The tie keys checked on 614 decisions jointly tied in both rankers, plus the "keys have bite" count (153).
- A check that does not depend on the `rl.debug.paths` dump.

The keys themselves are still covered:

- The tie-order set: 357 ties, Java's path taken in 356.
- The upstream path sets: hexes moved and ranks per path on 1,319 / 785 decisions.

What is no longer checked independently is the executed move against the stored ranking.

## Seed reproducibility (report only)

One real-Princess game was played twice per `--rng-seed`, on two JVMs at once. Setup:

- Woodland, Hunchback mirror, starts (8,1) / (8,16), up to 8 rounds.
- The RL side runs the `outcome_parity` policy.
- `megamek` `6463b6e96d`.
- Script: the session scratchpad's `seedcheck/run.py`.

What was compared per step: her unit's (round, hex, facing, prone) and the observation's `roll_log`.

| Seed | Her states | Roll records | Identical |
|---|---|---|---|
| 1001 | 3 | 4 | yes, both |
| 1003 | 6 | 7 | yes, both |
| 1002 | 7 | 8 | no |

On seed 1002 the two runs diverge at round 6: she is at (0,7) facing 0 in one run and at (1,5) facing 0 in the other. The roll streams differ from there on.

Upstream's creation-order tie rule does not make a seeded real-Princess game reproducible across JVMs in every game. The cause was not read: a tie the path list does not order, or the path enumerator thread's timing (docs/sim-status.md "Princess's candidate paths"). CLAUDE.md's statement on seeded Princess games stays as it is.

## Unit suite

4,365 passed and 2 failed at `-n 6` (591 s, run while other agents' jobs were on the machine): `test_workstation.py::test_train_queue_runner_is_not_a_job_its_lanes_are` and `test_pathfind_ext.py::test_eval_fails_at_start_when_the_compiled_form_is_expected`. Both pass when run on their own, and this branch touches neither one's code. Also green:

- the six tests;
- both rank-term modules;
- the hazard, sprint and readiness modules (706 passed);
- `ruff check .`;
- `test_tracking_docs.py` and `test_doc_consistency.py`.

## Addendum: T-600, candidates replay against the rank-term replay (branch `t600-downtown-enum`)

Question: the candidates test pins Downtown's enumeration off on 115 of 251 decisions and the ranked set on 25 of
197, while the rank-term terrain test finds 15 kept Java paths that are not sim candidates. Replay or sim?

### Diagnosis (measured before the prediction)

- The 251 path-set decisions are all in the rank-term Downtown set (same games). On the 165 both modules replay, the
  sim's candidate sets are identical under the two replays in 164 (seating moves only Locust s0 r2, the RL unit
  inside a building). Seating is not the gap.
- The two numbers count different things. T-600: every enumerated path both ways, keyed on MP and hexes moved (a
  route difference counts twice). FILTER: only the kept rows (≤ 98, mean 42 of 97 ranked), Java's side only,
  Engaged decisions on boards whose buildings stand.
- The candidates replay builds the board file's buildings where one fell. 24 of the 115 decisions have a fallen
  building (`bstate.rubble`, which the rank-term replay skips), and 19 of the 25 ranked-set decisions are among them.
- On the other 91, the ranked set is Java's in 76: the enumeration differs in paths `validatePaths` cuts.

### Prediction (written before the replay changes)

One shared replay helper (seating as `_seat`, the board at the decision with CF *and* the fallen buildings
collapsed: enumeration and validation read no line of sight) in the candidates replay:

- Downtown enumeration off: 115 → 91-101 (91 if the rubble explains all 24; 101 if they are off at the intact
  decisions' rate, 40 %). Ranked set off: 25 → 6-8 (the 6 with standing buildings, plus at most 2).
- No pin on Woodland, Desert or BattleForce 2 moves; on the other P1 files, only Downtown decisions replayed through
  the candidates helpers can move.
- Answer expected: T-600 is a real enumeration gap on ~91 decisions, nearly all in paths her validation cuts, plus a
  replay artifact (fallen buildings) on 24; not the seating.

### Results (branch `t600-downtown-enum`; no sim code changed)

The candidates replay (`test_princess_candidates._sim_lists`) is now the shared path-state replay: the board from
`reconstruct.board_at_decision` (CF, and with `collapse_fallen` the fallen buildings collapsed) and the units seated
by `reconstruct.seat_at_decision` (the rank-term modules' `_seat` / `_board_at` now call the same two functions).
`test_princess_unmoved._sim_lists` and the tie-break replay call it instead of their copies. It also wakes her crew,
as the candidates replay already did.

| Pin | Before | After | Owners |
|---|---|---|---|
| Downtown enumeration off (sim extra / Java extra / both) | 115 (52 / 22 / 41) | **105** (56 / 22 / 27) | T-640 (80 decisions), T-641 (37), T-522 (13), T-521 / T-643 (6) |
| Downtown ranked set off | 25 | **24** (all the Locust, seeds 0 and 2) | T-009 rubble (11), T-642 roof collapse rule (5), T-640 / T-643 |
| unmoved four-board expected damage, Woodland | 231 | 234 | the 3 `crew_unconscious` decisions, now woken |
| unmoved four-board paths compared / not candidates | 13,161 / 289 | 13,225 / 225 | |
| unmoved scoring-memo sample paths | 27,907 | 27,908 | |
| tie order: same set | 1,014 of 1,064 | 1,015 | one woken decision |

Unchanged: Woodland, Desert and BattleForce 2 pins, herding, long-range, water jump, both rank-term modules.

The prediction was wrong in both counts. Enumeration: 105, inside 91-101's upper half. The ranked set stayed at 24, not
6-8. Collapsing the fallen buildings fixed 10 of the 24 rubble decisions' enumerations, but not their ranked sets: the
sim has no rubble entry roll (T-009).

Answer: T-600 is real, not the replay. The seating moves no Downtown decision (one candidate set, Locust s0 r2). The
two tests count different things: every enumerated path both ways, keyed on MP and hexes, against Java's kept rows,
one way. The causes, by `java_bsteps` with its backward rule off (diagnostic only): the sim's backward steps onto low
roofs give 445 of the 472 sim-only paths. Without the rule Java holds 381 paths the sim lacks, so the rule is half right
(T-640). Java's jump pass lands on 3,240 roofs, the sim's on 312 (T-641). None of these paths is ranked by both.

Triage of the other lines (no port):

- **T-601** (BattleForce 2 bridge): real. No seating changes at any of its 19 decisions. Java's `adjustPathsForBridges`
  (PathEnumerator.java:626-660) rewrites a path across a bridge that holds her as a climb-mode path; the sim does not.
- **T-604**: not a seating artifact (her and the RL unit on open ground, stored elevation = seated). Cause not read.
- **T-605**: replay artifact. Both decisions have the RL unit moving second. The stored weapons are the after-move
  observation's: a left-arm weapon destroyed after her decision, intact in the previous round's record. Java's 14 / 13
  is that record's value. Owner T-562 (her own state before the move).

Gates: the six P1 files, both rank-term modules and `test_princess_scorer_inputs` (606 passed); the unit suite
(4,367 passed, 724 s at `-n 6`); `ruff check .`; `test_tracking_docs.py` and `test_doc_consistency.py`. The P2
files (hazard, LOS state, readiness, sprint) were not edited; they call `_units(d)`, whose signature is unchanged.
