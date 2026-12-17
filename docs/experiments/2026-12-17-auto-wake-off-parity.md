# T-361 / T-800: the parity gate's Java side with auto-wake off

> **Bottom line** — *Auto-wake off closes both flagged parity groups* · kind `validation` · verdict `confirmed`
> **Q:** With the bridge's autoWakePilot off (the new default), do the two groups flagged against megamek 6463b6e96d close as their attribution to T-361 predicts?
> **A:** Yes, more than predicted. LOSS gaps -8.0 -> -1.8 (Trebuchet Downtown) and -8.2 -> +3.5 (dual UrbanMech BF2), neither flagged; Java's RL pilot deaths 5.8 -> 0.0 and 4.5 -> 1.2 %. Full re-collection running.

Date: 2026-12-17 · Status: concluded for the two groups; the other 59 cells collecting (`javaref-6463b6e96d-nowake`)
Git: megamek-gym `t361-auto-wake-off` (code `be18928`, off `recollect-parity` `d7fcda0`); megamek `6463b6e96d` (read-only)

## Why

`auto_wake_pilot` (config, `JavaProcess`, RLGameRunner arg `autoWakePilot`) makes the Java RL client clear its copy of
a knocked-out pilot's flag before move enumeration: a prone unit is then offered a conscious pilot's moves, plays
a get-up at IMPOSSIBLE, falls, takes a pilot hit, and tries again (docs/java-bridge.md "Unconscious pilot"). The sim,
and Java without the option, offer the stay. The user decided on 2026-12-16 to follow Java: the option is off by
default and kept (it exists for a possible mode in which AI-run mechs play without pilot mechanics).

Every Java set behind the parity gate had it on, the reference rebuilt on 6463b6e96d included
([2026-12-16 entry](2026-12-16-recollect-parity-reference.md)). Against that reference 31 of 33 groups agree; the
two flagged ones, Princess Trebuchet Downtown (LOSS -8.0, SE 3.0) and dual UrbanMech BattleForce 2 (LOSS -8.2,
SE 3.0), were attributed mostly to auto-wake **from its signature only** (pilot deaths by controller, get-up
rolls, the 2+-pilot-hit bucket). Re-collecting them with the option off is the test of that attribution.

## What changed (commit `be18928`)

- Default off in `MegaMekConfig.auto_wake_pilot`, `JavaProcess`, `outcome_parity.JavaLane` (a cell's
  `java_auto_wake_pilot`, `outcome_parity.py run --java-auto-wake-pilot`), `collect_game_trace` /
  `collect_dual_game_trace` (a parameter), `java_corpus.py`. The smoke test `auto_wake_pilot` passes it on, as before.
- Recorded: every Java parity record carries `java_auto_wake_pilot`, every `meta.json` run `auto_wake_pilot`.
  `parity_gate.build_reference` refuses a set whose runs or records differ from the set's `auto_wake_pilot` in
  `parity_sources.json` (default off); a run or record without the field predates this and reads as on. The 10
  current source sets are marked on; the reference they build is unchanged (rebuilt to a scratch file: the 61 cells'
  Java statistics identical).
- `test_val_get_up_immobile::test_autowake_get_up` pins both settings (off: the sim's stay exactly; on: the conscious
  pilot's list, the known difference of that mode). `test_val_leg_loss` compares the legal lists on the true state and
  asserts a knocked-out pilot never tries a get-up.
- Traps of the option off, checked in the bridge (`RLBotClient.continueMovementFor`): the knocked-out unit is still
  asked every round, with one legal move (the stay); nothing truncates or times out on it (the per-game timeout is
  10 minutes of wall time, the round cap 40). Measured on the collection below: failed games, capped share and rounds.

## Prediction (committed before any game was collected)

From the stored records (`javaref-6463b6e96d`) and the gate's sim side (`gate-6463b6e96d/sim-newref`), pooled over
the two start pairs (sim / Java, % of games): Princess Trebuchet Downtown, RL unit dead of pilot hits 0.6 / 5.8,
LOSS 49.8 / 57.8; dual UrbanMech BF2, RL pilot deaths 1.9 / 4.5, opponent's 2.6 / 2.8, LOSS 35.8 / 44.0.
The sim side does not change (same tree, same seeds); only Java's does.

If the attribution is right:

1. **Princess Trebuchet Downtown.** Java's RL pilot deaths fall from 5.8 % to at most 2 % (the sim's 0.6, within
   noise); Java's LOSS falls by about the 4.4 points the entry attributed to T-361, so the LOSS gap goes from -8.0
   to about -3.6 (expected -1 to -6), **not flagged**. What remains is the (13,0) start's pushes (T-741 / T-157):
   the RL unit's push-off share there stays near Java's 24.5 %, and the (13,0) cell keeps most of its gap.
2. **Dual UrbanMech BF2.** Java's RL pilot deaths fall from 4.5 % to about 2 %; the LOSS gap goes from -8.2 to
   about -3 to -5.5 (T-361's share was put at up to 5.5 points; the 1-hit-bucket part, about 3 points, is T-801 and
   should stay), so probably **not flagged**, but this group may stay close to the threshold. The opponent's pilot
   deaths already agree (2.6 / 2.8) and should not move much.
3. Neither group's Java games show failed or stuck games: no FAILED line, the capped share moves by at most a few
   points (a knocked-out unit stands instead of falling again: a few more DRAW / CAP are possible).

**Refuted** if, in a group, Java's RL pilot deaths stay at 3 % or more (the option is not what kills the pilots),
or they fall but the LOSS gap stays at -6.5 or beyond (the deaths are replaced by other losses: the attribution
was wrong in size). Both groups closing to within the gate's thresholds with pilot deaths at the sim's level
confirms it.

## Setup

- Records: `runs/outcome_parity/javaref-6463b6e96d-nowake/` (beside the old sets, which stay as they are), the
  same plan as the 2026-12-16 re-collection (61 cells, 13,200 games, same cells, counts and seeds), driven by
  `tools/validation/parity_recollect.py` from pinned code (`code-<commit>/`), 4 lanes. The two flagged groups first
  (`--only`, 800 games), then everything else in the same folder (resumable, `start.sh`).
- Gate reading: a scratch sources file naming the new sets (`auto_wake_pilot` off), `reference build` to a scratch
  reference, `gate --only` the two groups' cells against it, and against the old reference on the same sim records.

## Results: the two flagged groups (800 Java games, 00:12-00:44)

800 / 800 games, 0 failed, 0 retries, every `jvm_check` ok, every record `java_auto_wake_pilot` false, every
`meta.json` run `auto_wake_pilot` false; 1,500 games an hour at 4 lanes. Gate (`--workers 3`, tree `021c382`, 1,600
sim games, the same seeds as the 2026-12-16 reading), run on a scratch reference built from the new sets, and on
the same sim records against the old sets (`--sim-records`; that reading reproduces 2026-12-16's to the decimal).
Sources, references, gate logs / JSON and the two scripts (`pilot_ends.py`, `affected.py`): `runs/outcome_parity/javaref-6463b6e96d-nowake/reading-two-groups/`.

| group | quantity | gap, auto-wake on (old) | gap, auto-wake off (new) | predicted | Java move (on -> off) |
|---|---|---|---|---|---|
| Princess Trebuchet Downtown | LOSS | **-8.0** (SE 3.0) | -1.8 | about -3.6 (-1 to -6) | 57.8 -> 51.5 |
| | WIN / DRAW | +5.2 / +2.8 | +0.5 / +1.2 | | 18.5 -> 23.2 / 23.8 -> 25.2 |
| | (8,1) / (13,0) LOSS | -8.8 / -7.2 | -1.8 / -1.8 | (13,0) keeps most | |
| Dual UrbanMech BF2 | LOSS | **-8.2** (SE 3.0) | +3.5 | about -3 to -5.5 | 44.0 -> 32.2 |
| | WIN / DRAW | +3.2 / +5.0 | -2.5 / -1.0 | | 28.8 -> 34.5 / 27.2 -> 33.2 |
| | (8,1) / (0,0) LOSS | -4.5 / -12.0 | +7.0 / +0.0 | (0,0) keeps ~3 (T-801) | |

Per-game quantities (pooled, % of games; sim / Java on -> Java off):

- RL unit dead of pilot hits: Trebuchet Downtown 0.6 / 5.8 -> **0.0**; dual UrbanMech 1.9 / 4.5 -> **1.2**
  (opponent 2.6 / 2.8 -> 1.8: the dual opponent is an RL client too).
- Games with 2+ RL pilot hits: Trebuchet 37.8 / 41.0 -> 38.5; UrbanMech 24.8 / 28.2 -> 22.5.
- Capped games: Trebuchet 21.5 -> 23.8, UrbanMech 26.0 -> 32.5; mean rounds 16.9 -> 17.3 and 20.5 -> 22.3 (a
  knocked-out unit stands instead of falling again); RL prone rounds a game 4.1 -> 6.0 and 1.5 -> 1.6.

Against the prediction: (1) right in direction and verdict, the gap closed further than predicted; the (13,0)
start, which the 2026-12-16 reading put on the RL unit's pavement pushes (T-741 / T-157), closed as well (-7.2 ->
-1.8): its share of that gap was auto-wake too, not pushes. (2) right in verdict, wrong in size: the whole gap
closed, including the ~3 points attributed to something else (T-801: the 1-hit bucket at (0,0)); the gap now sits at
+3.5 (z about 1.2). (3) right: no failed or stuck game. Neither refutation condition holds: pilot deaths fell to the
sim's level and both LOSS gaps are within one SE of 0 (Trebuchet) and 1.2 SE (UrbanMech). **Confirmed.** The Java
moves (-6.3, z about 1.8; -11.8, z about 3.4) are the setting's effect, the sim side being the same records.

One panel row stays flagged in the Trebuchet's (13,0) cell: RL prone rounds sim 5.39 against Java 2.91 (z 3.9;
2.29 with auto-wake on). Not an outcome flag; the sim's RL unit lies prone longer from that start (T-820).

## Results: the rest of the reference

Started 00:44 on 2026-12-17 in the same folder (`start.sh 4`, job `recollect-nowake`, ports from a leased block),
12,400 games queued, about 1,500 an hour at 4 lanes: about 8.3 h, done around 09:00 on a quiet workstation.
Status: `cd runs/outcome_parity/javaref-6463b6e96d-nowake && PYTHONPATH=$PWD/code-021c382 <venv>/bin/python
code-021c382/tools/validation/parity_recollect.py status --out .`; stop: `poetry run python ws.py stop
recollect-nowake`; resume: `runs/outcome_parity/javaref-6463b6e96d-nowake/start.sh [lanes]` (stored seeds skipped).
When done: point `parity_sources.json` at the new sets (`auto_wake_pilot` false), `reference build`, the gate on the
integrated tree, then `--record --causes` (T-581, T-800).

## Stored test sets collected with auto-wake on (tests/data)

Every Java-derived set under `tests/data` was collected with auto-wake on (the collectors' and `JavaLane`'s old
default). Auto-wake acts only on a decision of an RL-client unit whose pilot is out on the server: it wakes the
client's copy before the enumeration. Counted from the data (`affected.py`: the tested decision's or move's unit
with `crew_unconscious` true):

| set | states whose decider's pilot is out (prone) | how the tests treat them | cheapest re-collection |
|---|---|---|---|
| `java_corpus_states` (move states) | 97 of 966 (85 prone), from 81 source games (topup 85, ac10 11, skid 1) | mechanism `M-pilot-out` (9,195 list entries) | `java_corpus.py collect` of the topup set (and ac10) with the new default, then `slice`: M-pilot-out should vanish |
| `building_states` (inside records) | 8 of 408 (8 prone), from 2 games (`skid/dt_locust_0`, `topup/downtown_treb_treb_s1_5`) | 1 counted as M-pilot-out in `test_buildings_inside` | comes with the corpus re-collection (`building_states.py` on it) |
| `sprint_states` | moves 9 of 411 (3 games), melee steps 20 of 404 (9 of 36 games), all prone | skipped / "left out" counts in `test_sprint_java` | `tools/validation/sprint_states.py` on those cells |
| `physical_trebuchet_jenner_games` | 7 observations in 6 of 211 games (all prone) | replayed as they are | `tools/validation/physical_games.py`, those 6 seeds |
| `legal_list_states` | 0 (87 such states left out at build: prone_jump 81, gyro_prone 6) | stands | coverage comes back with the corpus re-collection |

No such state (the set stands): `rl_list_legality`, `java_corpus_breach_states` (fire / unit states only),
`java_corpus_building_states`, `skid_states`, `skid_unit_states`, `continued_turn_states`, `breach_episodes`
(no episode starts with the pilot out), `physical_stream_games`, `building_fire_states` and
`building_same_attack_states` (pilot out only in terminal `final_units`), and every Princess decision set
(`princess_*_states`, `princess_rank_terms_*`: Princess reads the server's units; auto-wake changes only the RL
client's copy). The affected states are not wrong Java data: each is what Java does with auto-wake on, and every
test already sets them apart. Re-collecting removes the carve-outs (T-821).

## Suites with the new default

Validation (`-m validation --trace-workers 2`): 362 passed in 23 min (both settings of
`test_autowake_get_up`, `test_val_leg_loss` on the true state). Integration (`--trace-workers 2`): 26 passed in
113 s (the `auto_wake_pilot` smoke test passes the option on explicitly). Unit (`-n 3`): 4,454 passed, 1 failed in 936 s, the
known `test_parity_gate` accepted-table checksum (waits for `--record`, T-581). `ruff check .` clean.

## Conclusion

The two groups flagged against megamek 6463b6e96d were the harness's auto-wake, entirely: with the option off (the
default now) Java's RL pilots stop dying in the get-up loop, Java's LOSS falls 6 and 12 points, and both groups sit
within the gate's thresholds. The 2026-12-16 reading under-attributed: the (13,0) push part of Trebuchet Downtown
and T-801's residue at (0,0) were auto-wake as well. The other 59 cells are being re-collected so the reference can
be rebuilt without it.

## Next steps

1. When the collection ends: check it as 2026-12-16's (`check_data.py` form), swap the sources, rebuild, gate on the
   integrated tree, record (T-800, T-581).
2. T-821: re-collect the stored sets above, cheapest first (`physical_games.py` 6 seeds, `sprint_states.py`), then the
   corpus.
3. T-820: the sim's RL unit lies prone longer from Downtown (13,0) (panel row).
