# Preta heat capacity: single sinks in the sim, double sinks in Java

Date: 2026-11-24 · Status: in-progress
Git: megamek-gym `cba54b0`, megamek `06515dd384`

## Hypothesis

A read-only scoping pass raised the suspicion that the sim sinks half the heat Java does for the
Preta C-PRT-O Invictus: its MTF says `Heat Sinks:11 Double`, the sim template carries
`heat_sinks=11` and every reader of that number (`heat.dissipate_heat`, the water bonus, the weapon
selector's heat budget in `firing.select_weapons_under_heat`) treats it as capacity. Nothing had
been run against Java.

Four questions, in order.

**1. Is it real?** Settled first, before this entry's predictions, with one Java game (dual-bot
Preta vs Preta on Woodland, naive firing, RL unit injected to heat 28, `--port 12000`, rng seed 1;
exact comparison through `tests/sim_validation/test_heat.validate_heat_generation`):

| Capacity assumed | Rounds validated | Rounds matching Java |
|---|---|---|
| 11 (the sim today) | 9 | 5 (every mismatch is a round with more than 11 heat to sink) |
| 22 | 9 | **9** |

Java: heat 28, +16 weapons +2 run → 24 at the next round (28 + 18 − 22); then 24 → 2 with no
firing. `Mek.getHeatCapacity()` adds 2 per `F_DOUBLE_HEAT_SINK` mount, and the bridge reports
`heat_sinks_total: 11` (a count, `Mek.heatSinks()`), which nothing compares. **Real.** The other
five sim units are `Single` in their MTFs (Trebuchet 18, Hunchback 13, Locust 10, Jenner 10,
UrbanMech 11), so only the Preta is affected.

What it does in the sim (from the code, before measuring). The Preta's two weapons make 10
(Snub-Nose PPC) + 5 (Light PPC) heat. Princess's heat budget is capacity − heat − movement heat
+ 5: with 11 that is 14 after a run, so the selector takes the Snub-Nose and drops the Light PPC
(15 > 14; the 5 damage does not beat the overheat disutility), every round. With 22 the budget is
25 and both fire every round at zero net heat. The sim's Preta has been fighting with one PPC.

**2. Fix** the sim to match Java, with validation that compares capacity rather than a count.

**3. How much does it move results?** Eval-only, on existing checkpoints, the same seeded games
played twice: once under the sim as it was (one heat point per sink: the *legacy* arm) and once
fixed. Predictions, written before any game was played on the fixed sim:

- *Firing.* Legacy: ≈ 1.0 heat-producing weapon per round in which the Preta fires. Fixed: ≥ 1.8
  (the Light PPC has a minimum range of 3 and both have range limits, so not exactly 2). Damage
  dealt per round by the Preta up by 30–50 %.
- *Preta vs Hunchback, Woodland* (the reach / predicted-reply / oracle-reply line; recorded
  42.7 / 50.0 / 56.1 greedy with ~40–50 % draws). Frozen policies on the fixed sim: wins **up by
  ≥ 10 points** in every arm, draws **down by ≥ 10 points**, losses flat or down. Arm order
  reach < predicted reply < oracle kept; the gaps between arms may shrink (a unit that kills
  faster needs the reply information for fewer rounds).
- *Preta mirror cells* (BASELINES): both sides gain the second PPC. Draws down, games shorter;
  greedy win % within ± 5 of the recorded cell, sign not predicted.
- *Opponents of other units*: unchanged by construction (only the Preta template changes); the
  legacy arm must reproduce the recorded evals within eval noise, which checks the instrument.

**Decision rule.**

- *Material* (→ prepare the retrain, question 4): the three-seed mean greedy win of the reach arm
  on Preta vs Hunchback moves by more than 3 points, or its draw share by more than 5, between
  the legacy and fixed arms (noise: ±1.2 seed spread, ~1 point eval). Otherwise note it and stop.
- *A recorded conclusion stands in direction* if the comparison it rests on keeps its sign on the
  fixed sim with the same seed separation it was claimed with (e.g. every predicted-reply seed
  above every reach seed). Its numbers are then superseded but the finding is not reopened.
- *A recorded conclusion is in doubt* if that comparison loses its seed separation, or if its
  stated mechanism is the Preta's damage rate. In particular "Preta vs Hunchback draws ~50 % under
  every objective; the headroom is per-round damage rate" (the motivation for firing control) is
  in doubt if the fixed-sim draw share of the frozen policies is below 30 %.
- Frozen policies were trained against the wrong heat model, so the fixed-arm numbers are a
  measurement of the bug's size, not new baselines. Only a retrain re-establishes the cells.

**4. If material:** prepare, not dispatch, the smallest retrain that re-establishes the Preta
baselines on the fixed sim.

## Setup

- Instrument: `tools/analysis/heat_capacity_effect.py` (new) — greedy games from a checkpoint with
  one env seed per game, played under `--legacy` (every sink worth 1) and fixed, W / L / D plus the
  Preta's weapons per firing round, damage per round and peak heat from the sim's `round_log`.
- Checkpoints (final, update 616): `cnn-preta-hb-reach__950{1,2,3}`, `cnn-preta-hb-pred__950{1,2,3}`,
  `cnn-preta-hb-reachreply__950{1,2,3}` (oracle reply on reach), and the five Preta mirror cells
  `cnn-mir-preta-<board>-reach__9401`.
- Venue: workstation, ≤ 4 processes. Nothing is written under `runs/`.

## Runs

## Results

## Conclusion

## Next steps
