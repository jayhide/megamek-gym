# T-361 / T-800: the parity gate's Java side with auto-wake off

> **Bottom line** — *Parity reference with auto-wake off: the two flagged groups re-read* · kind `validation` · verdict `in-progress`
> **Q:** With the bridge's autoWakePilot off (the new default), do the two groups flagged against megamek 6463b6e96d close as their attribution to T-361 predicts?
> **A:** Running.

Date: 2026-12-17 · Status: in-progress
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

## Results

Pending.
