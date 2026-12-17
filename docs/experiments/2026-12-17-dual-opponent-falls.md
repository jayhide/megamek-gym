# T-802: the dual arm's scripted opponent "falls less" than Java's second RL client

> **Bottom line** — *Dual-arm opponent falls: a snapshot-timing artefact* · kind `validation` · verdict `measured`
> **Q:** Why does the sim's scripted dual-arm opponent fall less than Java's second RL client in 22 of 27 cells while the RL side agrees?
> **A:** Measurement: the sim's dual row was taken at the RL unit's turn, Java's at the first mover's. Rows from the round start: opp falls mean z -2.52 -> -0.19 over 27 cells, 8 flags -> 0. No sim rule changed.

Date: 2026-12-17 · Status: concluded
Git: megamek-gym `t802-falls` from `parity-nowake` `fa66c8f`; megamek `6463b6e96d` (read-only, no JVM run)

## Question and the four candidates

T-802 ([2026-12-16](2026-12-16-recollect-parity-reference.md), unchanged with auto-wake off,
[2026-12-17](2026-12-17-parity-nowake-gate.md)): in the dual arm the sim's opponent shows fewer falls a game than
Java's second RL client (panel row `opp falls`, the record's prone transitions between per-round rows), the RL side
agrees. Candidates: a rule the sim misses, the moves offered / picked, the order of rolls or turns, or how falls are
counted.

**Hypothesis (written after reading the driver, before any game):** counting. `JavaLane.play` takes a round's row
from the round's *first* observation (`if rnd not in log.rows`); in the dual arm both clients are asked, so that is
the first mover's turn, before anyone moves. `_play_sim_game` takes the row at the RL unit's turn, which in rounds the
opponent moves first is *after* the opponent's move. An opponent that falls in round r and stands up first thing in
round r+1 (it moves first) is never prone in a sim row; the RL unit cannot stand before its own turn, so its count is
whole on both sides. Prediction: counted from the state at the round's start, the sim's opponent falls match Java
(summed z near 0) and the RL side does not move. Rejected if the round-start count still leaves summed z below -3.

## What was run (all measured, sim only)

- `falls2.py` (scratch, kept in the report): 400 sim games of each of the 27 dual cells, per side: fall events in the
  round log (`fell` on a move record), the record's count, and prone transitions between round-start states (the
  previous round's post-heat snapshot). Java: the stored records of `javaref-6463b6e96d-nowake` (100-400 a cell).
- The fix (below), then `outcome_parity.py gate --only '^dual__' --workers 3` (10,800 sim games, 235 s) and the
  nowake entry's `panel_z.py` (dual cells) on its records and on the gate-nowake records.

## Results

Summed z over the 27 dual cells (sum of z / sqrt 27; z = (sim - Java) / SE, both samples' SD):

| measure | opp side | RL side |
|---|---|---|
| record's count (row at the RL turn), 400-game probe | **-12.5**, 26 of 27 negative, 18 at abs(z) >= 2 | +0.7 |
| round-start states, same games | **-0.8**, 11 of 27 negative, 2 at abs(z) >= 2 | +0.8 |

Example cells (Java / sim old count / sim round start, falls a game): Jenner Downtown (8,1) 1.15 / 0.94 / 1.28;
Trebuchet Downtown (13,0) 1.03 / 0.66 / 0.90; Preta Downtown (13,0) 1.19 / 0.82 / 1.04. The two cells left at
abs(z) >= 2.58: Preta BF2 (8,1) 0.73 / 0.48 / 0.55 (z -2.8) and UrbanMech Woodland 0.29 / 0.16 / 0.17 (z -2.7);
about 0.3 such cells are expected by chance over 27, both under the gate's family-wise 3.5, both Java-limited (200 /
400 Java games). UrbanMech Woodland is one of T-887's cells; its 400 extra Java games will re-read it.

Fall *events* in the sim are symmetric between the roles over all 27 cells (0.937 RL / 0.933 opponent a game): the
1.66 / 1.41 of the 2026-12-16 probe was one cell's 100 games, not a role asymmetry. Neither a missing rule nor a
different move set is needed to explain the gap.

The panel after the fix (`gate --only '^dual__'`, same seeds; outcome gaps unchanged, every move +0.0):

| panel row, dual, 27 cells | before (gate-nowake records) | after |
|---|---|---|
| opp falls | mean z -2.52, 19 at abs(z) >= 2, 8 at >= 3.29, sum z^2 218.4 | mean z -0.19, 3, 0, 37.7 |
| opp prone rounds | -0.15, 0, 0, 24.6 | -0.00, 0, 0, 19.6 |
| opp dmg/round (before last) | -0.15, 2, 0, 25.5 | -0.31, 2, 0, 25.9 |
| rl falls | +0.11, 4, 0, 32.5 | +0.13, 4, 0, 32.5 |

Java's side of the count is sound by construction (the first observation of the round is taken before either unit
moves) and by agreement (the sim's round-start count matches it in 25 of 27 cells within 2 SE). The Princess arm is
untouched: Java's Princess arm has only the RL client's observations, so both sides take the row at the RL turn there
and its opponent count is short by the same rule on both (consistent, not comparable to the dual arm's).

## The fix

`tools/validation/outcome_parity.py` `_play_sim_game`, dual arm only: the row is taken where the movement phase opens
(a wrap of the game instance's `_open_round`, both units alive), the RL-turn snapshot only if the round has none.
`GameLog`'s docstring says which observation each arm's row is. Test first:
`tests/test_outcome_parity.py::TestSim::test_dual_arm_rows_are_the_round_start_state` (12 dual Jenner Downtown games:
every row equals the previous round's post-heat state; failed before the fix, `hp` 118 != 122).

What changes with it (records only; no sim rule, no game, no outcome): in dual-arm sim records the per-round `trace`
rows of rounds the opponent moved first, and every per-game quantity read from rows: `opp falls`, `prone_rounds`,
`dmg_pre_final`, `first_dmg_round`, `leg_round`, `crippled_round`, `heat_mean` / `hot_rounds` / `shutdown_rounds`
(rows of the same round, heat unchanged by a move except a fall's), the crit counters of `mid[-1]`, and a dual game
whose opponent is destroyed in its opening move now has that round's row (Java's has it too). `fire_range` and
`stale_obs` do not change. Not run: the whole-tree gate (the Princess arm's code path is unchanged), `game_hash.py`
and `behaviour_diff.py` (they replay games, not parity records; no sim file is touched).

## Conclusion

T-802 is a measurement artefact of the sim's parity driver, closed by the fix. The dual arm's largest systematic
panel difference is gone; what is left in that row is at chance level. No sim error, nothing for the next retrain.

## Next steps

- None for T-802. `tools/analysis/knockdown_value.py` reads both arms' rows, RL side only; its docstring now says
  which observation each arm's row is (its dual-arm opponent rows are clean from here on, still unused).
