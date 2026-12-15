# Preta heat capacity: single sinks in the sim, double sinks in Java

> **Bottom line** — *Preta heat capacity: single sinks in the sim, double in Java* · kind `sim-port` · verdict `confirmed`
> **Q:** Does the sim sink half the heat Java does for the Preta, and how much of the Preta record does that move?
> **A:** Yes: the sim's Preta fought with one PPC. Fixed, Preta vs Hunchback rose 42 to 73 (reach), 49 to 82 (predicted reply), 55 to 87 (oracle); ordering held. A retrained oracle arm later led reach by +10.1.

Date: 2026-11-24 · Status: concluded (2026-11-25) — sim fix, replays and the wave A retrain (on sim `367da2a`; **records of that sim, not BASELINES cells**: mirror cells 70–80 %, reach arm 75.7 / 11.5 / 12.8, wave-B gate fired, wave B prepared and not dispatched) — **real; the sim's Preta fought with one PPC. The same policies on the corrected sim: Preta vs Hunchback 42 → 73 (reach), 49 → 82 (predicted reply), 55 → 87 (oracle); draws 51 → 24 %. Retrain prepared, not dispatched**
Git: megamek-gym `cba54b0` at the entry, fix `ac6731a`, validation `c18e59f`; megamek `06515dd384` → `2d7238c7be` (`crit_state.heat_capacity`)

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

- Fix (`ac6731a`): `UnitTemplate.heat_sink_capacity` (1 single, 2 double; Preta 2) and
  `Unit.heat_capacity` = working sinks × that. It replaces the sink count in `heat.dissipate_heat`,
  the water bonus (`min(6, capacity)` submerged; leg sinks × per-sink capacity standing in depth 1)
  and Princess's heat budget in `firing.select_weapons_under_heat`. A destroyed double sink removes
  2 (`heat_sinks_destroyed` already counted sinks, as Java's `damagedHeatSinks()` does).
- Validation that would have caught it:
  - `tests/test_val_unit_state.py::TestHeatSinkCapacity` — the pristine Java unit of all six sim
    units; sink count and heat capacity compared exactly. Needs the new bridge field
    `crit_state.heat_capacity` = `Mek.getHeatCapacity()` (megamek `2d7238c7be`; the bridge only
    reported counts, and nothing compared them).
  - `tests/test_val_heat.py::TestDoubleHeatSinkCapacity` — a Preta heat trace against Java, exact;
    with capacity 11 three of its five rounds fail.
  - `tests/test_heat_capacity.py` (unit, no JVM) — every template's sink count and type against the
    `Heat Sinks:` line of its MTF; dissipation; the Preta's budget.
- Instrument: `tools/analysis/heat_capacity_effect.py` — greedy games from a checkpoint, one env
  seed per game (1000–1499), the same seeds under each rule set; W / L / D plus weapons per firing
  round and damage per round from the sim's `round_log`. Rule sets are patched in the tool:
  `trained` (1 heat per sink, autocannon ammo never spent: the sim every checkpoint here was
  trained and evaluated on), `heat` (the heat fix alone), `ammo` (finite ammo alone), `fixed`
  (both). 500 games per checkpoint per arm. Nothing is written under `runs/`.
- Checkpoints (final, update 616): `cnn-preta-hb-reach__950{1,2,3}`, `cnn-preta-hb-pred__950{1,2,3}`,
  `cnn-preta-hb-reachreply__950{1,2,3}` (oracle reply on reach), and the five Preta mirror cells
  `cnn-mir-preta-<board>-reach__9401`.
- Venue: workstation, 4 processes, from clean worktrees of two commits (other agents were editing
  the sim): `ac6731a` for the four-arm decomposition and `c18e59f` for the sim as it stands.

**A second rule changed under this measurement.** The first legacy replay did not reproduce the
recorded evals (predicted-reply seed 9501: 65.5 % wins against a recorded 50.5). The cause was not
the instrument: commit `e7f94fe` (2026-11-24, the UrbanMech diagnosis) had made autocannon ammo
finite, and the Hunchback's AC/20 has 10 rounds. Hence the `ammo` arm, and the `trained` arm that
undoes both rules and does reproduce the records. While the replays ran, `270ee95` (empty-bin
cross-validation) added Princess's ammo conservation and three smaller fixes, which changes how
often the Hunchback runs dry — hence the second snapshot. "Current sim" below is `c18e59f`.

## Runs

No training. Replays, 2026-11-24 → 25, workstation:

- `ac6731a`, arms `trained, ammo, heat, fixed` on the nine Preta-vs-Hunchback checkpoints and
  `trained, fixed` on the five mirror cells: 23,000 games.
- `c18e59f` (current sim), arm `fixed` on all fourteen: 7,000 games.
- Incidental, `c18e59f`, `trained, fixed`, 300 games each: the four open-board Hunchback mirror
  cells and one Trebuchet-vs-Hunchback checkpoint (does the ammo rule move other cells?).

## Results

### Firing

The Preta's weapons per firing round, three-seed means (the opponent Preta in the mirror cells
shows the same step, 1.03 → 1.68):

| | trained rules | heat fix |
|---|---|---|
| Weapons per firing round | 1.07–1.09 | 1.67–1.73 |
| Firing rounds with both PPCs | 7–9 % | 67–73 % |
| Damage dealt per round, vs Hunchback | 3.3–3.6 | 4.3–5.2 (+32 to +44 %) |

Predicted ≥ 1.8 weapons; it is 1.7 (the Snub-Nose PPC is out of range or its arm is gone in a
quarter of firing rounds). Under the old rule both PPCs fitted the budget only from zero heat on a
round the Preta walked or stood (11 − 1 + 5 = 15), which is the 7 %; the Desert mirror policy had
found that and already fired both in 62 % of its firing rounds.

### Preta vs Hunchback, Woodland (3 seeds × 500 games per cell)

| Arm | Recorded (2 × 1000 evals) | `trained` replay | Heat fix alone | **Current sim** (`c18e59f`) | W per seed, current sim |
|---|---|---|---|---|---|
| reach | 42.7 / 8.8 / 48.5 | 41.6 / 7.7 / 50.7 | 74.9 / 3.7 / 21.3 | **73.3 / 2.6 / 24.1** | 74.2 / 70.2 / 75.6 |
| predicted reply | 50.0 / 8.4 / 41.5 | 49.3 / 7.6 / 43.1 | 81.3 / 5.2 / 13.5 | **82.0 / 3.7 / 14.3** | 82.6 / 83.4 / 80.0 |
| oracle reply | 56.1 / 7.0 / 37.0 | 55.3 / 8.3 / 36.4 | 82.5 / 5.3 / 12.3 | **86.5 / 3.7 / 9.8** | 85.4 / 86.2 / 87.8 |

Cells are greedy W / L / D %. Game length falls from 33–34 rounds to 25–30.

- The `trained` arm reproduces the recorded evals within 1.1 points in every arm, so the
  instrument and the two patches are right.
- **The heat fix is worth +27 to +33 wins to the frozen policies**, nearly all of it from draws
  (51 → 21, 43 → 14, 36 → 12 %), the rest from a third to a half of the losses. Prediction (≥ +10 wins, ≥ −10 draws) met three times
  over. By the decision rule the effect is material.
- **Arm order and gaps survive on the current sim**: every predicted-reply seed above every reach
  seed (80.0–83.4 vs 70.2–75.6), every oracle seed above every predicted-reply seed (85.4–87.8).
  reach → predicted +8.7 (recorded +7.3), predicted → oracle +4.5 (recorded +6.1), reach → oracle
  +13.2 (recorded +13.4). Each mean carries ~1.3 points of sampling error.
- The ammo rule on its own depends on which version of it: finite ammo *without* conservation
  (`ac6731a`, the `ammo` and `fixed` arms there) is worth another +4 / +18 / +15 to reach /
  predicted / oracle alone and gives 77.7 / 89.7 / 91.1 with both fixes, because the policies that
  hold close range run the AC/20 dry. With Princess's ammo conservation (`270ee95`) the Hunchback
  seldom does, and the current sim sits within 1–4 points of the heat-only arm. The current-sim
  column is the one to read; the intermediate sim existed for a day and nothing was trained on it.

### Preta mirror cells (seed 9401, 500 games per cell)

| Board | Recorded W (draw %) | `trained` replay W / L / D | **Current sim** W / L / D | Rounds, trained → current |
|---|---|---|---|---|
| Woodland | 67.1 (6) | 68.8 / 25.4 / 5.8 | **74.6 / 23.2 / 2.2** | 22.7 → 16.7 |
| Desert Mtn 2 | 73.1 (20) | 71.6 / 8.8 / 19.6 | **68.0 / 11.0 / 21.0** | 29.2 → 28.4 |
| BattleForce 2 | 73.2 (2) | 73.0 / 25.8 / 1.2 | **79.0 / 20.4 / 0.6** | 19.4 → 14.2 |
| Downtown | 9.6 (85) | 15.6 / 5.2 / 79.2 | **17.2 / 6.8 / 76.0** | 36.1 → 35.1 |
| Grasslands 32×17 | 61.6 (8) | 56.0 / 34.0 / 10.0 | **72.2 / 26.2 / 1.6** | 25.4 → 18.6 |

Predicted "within ± 5, sign not predicted": wrong on three boards (+5.8, +6.0, +16.2), all upward;
the trained side gains more from the second PPC than Princess does. Draws go on the three flat
boards as predicted and games are a quarter to a third shorter. Desert does not move (its policy
already fired both PPCs) and Downtown does not move (its draws are games without line of sight).
The Downtown `trained` replay differs from the record because the deployment fix of 2026-11-16
came after it; the Grasslands replay is 5.6 below its record, 2.5 standard errors, unexplained.

### Other cells with a Hunchback in them (incidental)

Open-board Hunchback mirror cells and Trebuchet vs Hunchback end in 9–10 rounds, before an AC/20
bin empties, and do not move between the old ammo rule and the current sim (300 games each:
Woodland 75.3 → 76.0, BattleForce 2 81.7 → 81.3, Grasslands 81.0 → 81.0, Trebuchet vs Hunchback
59.7 → 61.7). The Hunchback mirror on Desert Mountain 2, a 15–18-round game, falls 74.7 → 64.7
with draws 11 → 22 %: that BASELINES cell (75.5) is probably superseded by the ammo rules. Two of
these old-rule replays sit 6–7 points above their recorded evals (Grasslands 81.0 vs 73.5,
Trebuchet vs Hunchback 59.7 vs 53.4; 2–3 standard errors at 300 games), so for these cells the
`trained` patch at `c18e59f` is not a clean restoration of the sim they were evaluated on, and
only the difference within the replay should be read.

### Templates and other readers of sink capacity

- Sink type and count, all six templates against their MTFs and against Java: Trebuchet 18 single,
  Hunchback 13 single, Locust 10 single, Jenner 10 single, UrbanMech 11 single, Preta 11 double.
  Only the Preta was wrong.
- Readers of capacity in the sim: `heat.dissipate_heat`, `heat.compute_water_heat_bonus`,
  `firing.select_weapons_under_heat` (also behind the reply and predicted-reply planes'
  expected-damage estimate). All three fixed. The sim's Princess path ranker does not read heat at
  all (it sums every weapon in range, where Java caps the enemy's plan at capacity − heat + 5);
  that simplification predates this and is unchanged.
- Found while checking, **not fixed** (unit.py was under another agent's edits; each needs its own
  Java trace):
  1. `TBT_5S.leg_heat_sinks` is 0, but the Trebuchet's MTF (and the template's own
     `heat_sink_slots`) puts two sinks in each leg. Standing in depth-1 water the sim gives it no
     cooling bonus; Java gives min(6, 4). The other three leg-sink units carry 4.
  2. The UrbanMech's MTF has a heat sink in the head; the template's `heat_sink_slots` has none
     there, so the head's critical-slot table is one entry short.
  3. The depth-1 bonus counts the template's leg sinks whether or not they have been destroyed.
  4. Java adds 1 heat for a stand-up attempt (`MovePathHandler`: `heatBuildup += 1`); the sim's
     `apply_heat` and the heat validator do not. `-m stochastic --rng-seed 7` fails
     `test_jenner_heat_generation` by exactly 1 on one round, identically at the commit before
     this entry's changes (whether that Jenner had just stood up was not traced).
  5. Java's naive firing strategy reports 16 weapon heat for the Preta (15 + 1 for the AMS). The
     validators take weapon heat from Java, so nothing mismatches; whether the sim's AMS heat
     accounting agrees in a game with missiles was not checked.

## Conclusion

1. **Real.** Java sinks 22 heat per turn for the Preta; the sim sank 11, and because Princess
   budgets her fire against the same number, the sim's Preta fired one PPC per round where Java's
   fires two. Fixed, with a capacity comparison for every sim unit in the validation suite.
2. **Material.** Without any retraining the reach-on policies go from 42 to 73 % wins against the
   Hunchback and from 51 to 24 % draws; the Preta mirror cells on the flat boards rise 6 to 16
   points. Every Preta number in the log was measured on the wrong unit.
3. **What stands in direction, numbers superseded** (frozen policies on the current sim keep the
   comparison with the seed separation it was claimed with):
   - reach < predicted reply < oracle reply on Preta vs Hunchback, with gaps close to the recorded
     ones (+8.7 / +4.5 against +7.3 / +6.1): the reply-oracle ceiling
     ([2026-11-09](2026-11-09-reply-woodland.md)), "reach falls well short of it"
     ([2026-11-10](2026-11-10-enemy-reach-channels.md)) and "predicted-reply planes recover about
     half or more" ([2026-11-11](2026-11-11-predicted-reply-channels.md); 66 % of the frozen gap
     now, against 54 %). The policies still have to be retrained before any of these is a number.
   - Downtown is a line-of-sight stalemate for the Preta (unchanged), so the Preta / Downtown
     riders in the multi-board and pool-vs-budget entries are not reopened.
   - The Preta's flat-board mirror cells: superseded upward.
   - Not re-measured, and resting on the same pairing: the auxiliary-head null, the reply
     robustness probe, the distribution-carrying planes, the ghost-facing split, the
     predictor-accuracy dose and the privileged-critic probe. Their comparisons are between arms
     that the replays show keep their order, so they are filed here, but every figure in them is a
     fraction of gaps measured on the old sim.
4. **What is in doubt:**
   - *"Preta vs Hunchback draws ~50 % under every objective; a conversion ceiling; the headroom is
     per-round damage rate, so firing control"* ([2026-10-07](2026-10-07-woodland-baseline-preta-testbed.md),
     [2026-10-20](2026-10-20-preta-objective.md), `CLAUDE.md` Future Goals 4, SUMMARY). The
     diagnosis named the right symptom, and its cause was the sim: the same policies draw
     24 / 14 / 10 % with the second PPC, under the 30 % line set above. This pairing no longer
     motivates firing control. The four objective arms of 2026-10-20 (time cost, draw penalty,
     anneal, 25-round cap) were tested on a unit that could not finish a Hunchback inside the cap;
     their "policy invariant to the objective" is unknown on the corrected sim.
   - *"Every unit but the Preta wins 70–88 % on open boards; the Preta is the slow-attrition unit
     (two PPCs on 11 heat sinks, ~4 damage per round)"* (mirror survey, BASELINES "How to read it",
     SUMMARY). Frozen policies already score 72–79 with about 2 % draws or fewer on three of the
     four open boards.
   - *How much headroom the pairing has left.* Frozen reach policies win 73 %; retrained ones will
     win more. If the retrained reach arm is near 90 the opponent-information line has nothing
     left to measure here and needs another testbed.
5. **Retrain prepared, not dispatched** (below).

## Prepared retrain (not dispatched)

Needs the sim at `c18e59f` or later on the box (`git push box master` and a queue-container
restart once the UrbanMech queue is done; training is sim-only, so the Java commit is not needed
there). Current defaults, so `cover_requires_los: true` (the old cells had it off; the replays
above, not the retrain, are what isolates the heat rule). Configs `configs/preta_dhs/`; both queue
files pass `train_queue.py --parallel 8 --dry-run`.

**Wave A — `configs/queue_preta_dhs.yaml`, 8 runs, one fill of the box, ~54 lane-hours, ~12 h
wall** (old-sim run times: Preta mirror cells 5.7–11.6 h, reach arm 5.2 h each): the five Preta
mirror cells (seed 9401) and the reach arm of Preta vs Hunchback (seeds 9501–9503), 2 × 1000
deterministic evals each.

Predictions:
- Preta vs Hunchback, reach: ≥ 85 % greedy, ≤ 10 % draws, every seed above the frozen 73.3.
- Mirror, Woodland / BattleForce 2 / Grasslands: 75–85 with ≤ 3 % draws (inside the other units'
  band). Desert 70–80. Downtown 55–75 (the `cover_requires_los` rider scored 66.2 on the old sim).

Decision rule:
- The new cells replace the Preta row of BASELINES whatever they are.
- Reach arm ≥ 90 with ≤ 5 % draws → the pairing is saturated for the opponent-information line;
  do not run wave B, and pick that line's next testbed from the cells that still draw or lose.
- Reach arm ≤ 85 or ≥ 10 % draws → wave B is an experiment.
- In between → wave B's oracle arm only (3 runs), to size the ceiling first.

**Wave B — `configs/queue_preta_dhs_reply.yaml`, 6 runs, ~50 lane-hours, ~10 h wall**: reach +
oracle reply (3 seeds) and reach + predicted reply (3 seeds; frozen predictor from the old-sim aux
run, its accuracy on the new states is logged). Predicted, if run: oracle ≥ reach + 5 with every
seed above every reach seed; predicted reply recovers at least half of that. A retrained oracle arm
within 3 of the reach arm closes the line on this pairing.

`tools/analysis/survey_table.py` reads `cnn-mir-<unit>-<board>-reach__9401__*`; the new runs are
`-dhs`, so the close-out needs the same handling the UrbanMech `-ammo` runs get.

## Amendment 2026-11-25: wave A restated for the final sim (written before launch)

The predictions and the wave-B gate above were written for the sim at `c18e59f`. Since then the sim
gained the TN-13 hold and ammo conservation ([empty-bin](2026-11-24-empty-bin-crossval.md)), the
template fixes and ejection on an ammo explosion ([templates](2026-11-25-unit-template-crossval.md)),
and the get-up piloting roll, Java's fall rules, the CASE exception, engine hits from a lost side
torso, per-slot crits and a heat budget that no longer subtracts this round's movement heat
([get-up roll](2026-11-25-get-up-roll.md)). The candidate for the box is `c8b120e`. Yesterday's
text stands as written; this section replaces it for the launch.

**Anchor: the frozen policies on `c8b120e`** (clean worktree, 500 seeded greedy games per
checkpoint, same instrument and seeds as above; W / L / D %):

| Preta vs Hunchback | `c18e59f` | **`c8b120e`** | W per seed, `c8b120e` |
|---|---|---|---|
| reach | 73.3 / 2.6 / 24.1 | **75.1 / 5.7 / 19.2** | 76.6 / 73.4 / 75.2 |
| predicted reply | 82.0 / 3.7 / 14.3 | **81.5 / 6.1 / 12.4** | 82.2 / 81.2 / 81.0 |
| oracle reply | 86.5 / 3.7 / 9.8 | **85.2 / 5.3 / 9.5** | 83.8 / 85.2 / 86.6 |

| Preta mirror | Woodland | Desert Mtn 2 | BattleForce 2 | Downtown | Grasslands |
|---|---|---|---|---|---|
| `c8b120e`, W (draws) | 75.4 (1) | 71.8 (15) | 77.8 (1) | 14.4 (78) | 71.0 (2) |

Arm order and seed separation hold on the final sim (reach ≤ 76.6 < predicted 81.0–82.2 <
oracle 83.8–86.6). Two things changed in kind: losses doubled to 5–6 % in every arm (the Preta
that loses its left torso now carries two engine hits; falls land on rear armor), and the oracle
policies' whole advantage over reach is draws (19.2 → 9.5), losses flat — as it was on the old sim.

**Predictions, wave A on `c8b120e`** (2 × 1000 deterministic evals per run):

| Cell | Wins % | Draws % | Note |
|---|---|---|---|
| Preta vs Hunchback, reach (3 seeds) | 80–88, every seed above the frozen 75.1 | 8–14 | losses 4–8; central guess 84 / 6 / 10 |
| Mirror Woodland | 76–84 | ≤ 3 | |
| Mirror BattleForce 2 | 78–86 | ≤ 3 | |
| Mirror Grasslands | 72–82 | ≤ 4 | |
| Mirror Desert Mtn 2 | 70–80 | ≤ 15 | |
| Mirror Downtown | 50–72 | ≤ 30 | `cover_requires_los` on; the old-sim rider scored 66.2 |

**Decision rule (replaces "reach ≥ 90 closes the line" and "reach ≤ 85 or draws ≥ 10 %").** The
gate is now on the retrained reach arm's **draw share** D (three-seed mean), not on its wins:

- Why draws: on both sims the oracle's gain is converted draws and nothing else; it converts about
  half of them (frozen: 19.2 → 9.5). Losses are now 5–6 % whatever the arm, so wins top out near
  94 and a wins threshold would mix the two.
- Expected oracle gain ≈ D / 2. With three seeds per arm and a seed spread of ~1.5 points, a gain
  under ~3 points cannot be separated from seeds.
- **D ≥ 10 %** → wave B (both arms): expected gain ≥ 5.
- **D ≤ 6 %** → the pairing is closed for the opponent-information line (expected gain ≤ 3); pick
  the line's next testbed from cells that still draw.
- **6 % < D < 10 %** → wave B's oracle arm only (3 runs), to size the ceiling first.
- The new cells replace the Preta row of BASELINES whatever they are, with the caveats below.
- Firing control: if D ≤ 10 % the pairing stays withdrawn as its motivating case. If the retrained
  reach arm still draws more than the frozen 19 %, that is reported and diagnosed by replay, not
  read as a ceiling.
- If the sim commit moves before launch in a way that changes play, the frozen reach arm is
  replayed on the new commit first and this table is re-anchored; a doc- or test-only move changes
  nothing.

**Caveats that travel with every number from this wave** (open rule gaps, each waiting on a user
decision or a Java test hook):

- No forced withdrawal in the sim (Java's Princess walks a crippled unit off the board).
- The sim ends a game when a unit is prone with a destroyed leg; Java does not. On the frozen
  policies that rule ends 2 + 28 of 200 Preta-vs-Hunchback games (Preta out / Hunchback out) and
  13 + 27 of 198 decided Preta mirror games. Up to 14 points of the Preta-vs-Hunchback win share
  therefore rest on a rule that stands in for the withdrawal; if the rule is changed these cells
  need an eval-only replay at least.
- Piloting-roll target numbers for damaged units are not cross-validated (the sim adds +1 per gyro
  hit and nothing for leg actuators; Java's source says +3 / +1 each / +5).
- No pilot damage. The second movement decision after a failed get-up is fixed, not the policy's.

**Queue.** Wave A is dispatched inside `configs/queue_box_20261125.yaml`, combined with the
Hunchback Downtown time-cost experiment ([entry](2026-11-24-hbk-time-cost.md)): 16 training runs,
8 lanes, Preta runs first. `configs/queue_preta_dhs.yaml` is kept as the wave-A-only file and is
not the one to copy. Estimated wall ~12 h (Grasslands is the tail; the Preta's games are a quarter
to a third shorter than on the old sim, which shortens nothing per step). Dry run read 2026-11-25.

## Wave A runs (2026-11-25)

Launched 2026-11-25 10:47 UTC on the box: queue dir `runs/queue__20261125_104712` (inbox file `99d-preta-hbk-timecost.yaml`, `configs/queue_box_20261125.yaml`), 8 lanes. Deployed commit megamek-gym `56d3c70`; its sim is `367da2a` (`git diff 367da2a..56d3c70 -- megamek_gym/` is empty), i.e. `c8b120e` plus the five third-review fixes ([get-up roll entry](2026-11-25-get-up-roll.md), section F). The frozen reach anchor re-measured on `367da2a` by the director's review: 74.6 / 5.4 / 20.0 (seeds 74.8 / 75.6 / 73.4, 500 games each) against 75.1 / 5.7 / 19.2 on `c8b120e`; unchanged, so the amendment's predictions and gate stand as written.

## Wave A results (2026-11-25, closed out the same day)

Queue finished 20:28 UTC, 48 / 48 entries succeeded, 9 h 41 wall (Grasslands 7.4 h, the reach arm
4.9 h each, the other mirror cells 3.9–5.8 h; every lane faster than on the old sim). 2 × 1000
deterministic evals per run.

**These are records of the sim at `367da2a`, not BASELINES cells.** Since the launch, master has
changed against Java in ways that change play for both units here: fire-plan selection (`054ebdd`),
simultaneous weapon fire, six damage-resolution rules, edge-line LOS, critical transfer inward
(`9681c36`), the observation order (`f6983d3`), with the leg-loss rules and opponent start zones
still in progress. BASELINES.md is not regenerated from these runs.

| Run (`…-dhs__<seed>__20261125_1047*`) | W / L / D % | Rounds | Predicted W | Predicted D | |
|---|---|---|---|---|---|
| `cnn-mir-preta-woodland` 9401 | 80.1 / 19.2 / 0.7 | 14.2 | 76–84 | ≤ 3 | in range |
| `cnn-mir-preta-bf2` 9401 | 78.8 / 20.9 / 0.3 | 13.8 | 78–86 | ≤ 3 | in range |
| `cnn-mir-preta-grass` 9401 | 73.7 / 25.2 / 1.1 | 14.7 | 72–82 | ≤ 4 | in range |
| `cnn-mir-preta-desert` 9401 | 71.5 / 24.4 / 4.2 | 16.7 | 70–80 | ≤ 15 | in range |
| `cnn-mir-preta-downtown` 9401 | 70.1 / 23.8 / 6.2 | 19.9 | 50–72 | ≤ 30 | in range |
| `cnn-preta-hb-reach` 9501 | 74.5 / 12.8 / 12.7 | 23.1 | 80–88 | 8–14 | **wins low** |
| `cnn-preta-hb-reach` 9502 | 76.8 / 10.0 / 13.2 | 23.7 | | | **wins low** |
| `cnn-preta-hb-reach` 9503 | 75.8 / 11.7 / 12.5 | 22.8 | | | **wins low** |
| reach, three-seed mean | **75.7 / 11.5 / 12.8** | 23.2 | 80–88 (central 84 / 6 / 10) | 8–14 | losses 11.5 against 4–8 predicted |

- **Mirror cells: all five inside their predicted ranges.** On the three flat boards the Preta
  wins 74–80 % with about 1 % draws; Desert loses its draws (15 → 4 %) for losses; Downtown is 70 %
  with 6 % draws where the frozen old policy scored 14–17 % with 76–78 % draws.
- **Reach arm: the wins prediction was wrong.** Retraining did not raise the win share over the
  frozen old policies on the same sim (74.6 / 5.4 / 20.0 at `367da2a`, the director's re-measure;
  75.4 / 5.7 / 18.9 in the replay below): it moved about 7 points of draws into 6 points of losses.
  Replayed from a clean worktree at the deployed commit (500 seeded games per checkpoint, same
  seeds): the retrained policies deal 4.8–5.2 damage per round against the frozen policies'
  4.2–4.4 and take 1.2–1.3 against 0.6–0.7, in games four rounds shorter (23–24 against 27–28).
  They close and trade where the old ones kept their distance. Seed 9501 is below the frozen
  anchor, against "every seed above 75.1".
- **Wave-B gate: fired.** The draw share is 12.8 % ≥ 10 %, the branch "wave B, both arms"; by the
  rule's own arithmetic the oracle's expected gain is about 6 points. Wave B is **prepared and not
  dispatched** (`configs/queue_preta_dhs_reply.yaml`, dry-run read). Because the sim has moved,
  wave A's reach runs cannot be its reference: the file now carries the reach arm again (9 runs:
  oracle × 3, predicted reply × 3, reach × 3), to be trained together on whatever commit is
  deployed. The reply layouts' expected-damage planes changed with `054ebdd` and step slower, so
  the old lane-hour estimate (~50) does not hold; time the first updates.

**What survives the later sim changes, as an expectation:**

| Conclusion | Expected to survive? |
|---|---|
| The Preta is not the outlier unit: flat-board mirror cells in the other units' band, ~1 % draws | Yes in kind. It follows from two PPCs per round on both sides, which none of the later fixes touches; the levels will move a few points (fire-plan selection and simultaneous fire apply to both Pretas) |
| Preta / Downtown is winnable under `cover_requires_los` (70 %, 6 % draws) | Probably. Same sign as the old-sim rider (66.2); it rests on the reward flag and line of sight. Opponent start zones, in progress, bear directly on Downtown cells and could move it most |
| Retrained reach arm ≈ frozen in wins; draws 13 %, losses 12 % | **No, not as numbers.** The losses are the part most exposed: the Hunchback's fire plan, simultaneous fire, crit transfer and the leg-loss rule all act on a close-range trade. Whether retraining still trades draws for losses has to be re-measured |
| The wave-B gate (draws ≥ 10 %) | Marginal. 12.8 against a 10 % line on a superseded sim is not a standing decision; re-anchor on the corrected sim with a frozen replay before spending ~9 lanes |
| reach < predicted reply < oracle | Untested since `c8b120e` on frozen policies, and the reply planes themselves changed (`054ebdd`); open |

**Firing control.** The half-drawn matchup that motivated Future Goal 4 is gone under retraining
as it was under replay: the retrained Preta draws 13 % and loses 12 %, and it already fires both
PPCs in about 70 % of its firing rounds. What is left of the non-wins is split between games that
time out and a close-range trade it loses, neither of which this measurement attributes to weapon
selection. The pairing does not supply the motivation; see the BACKLOG row "Re-derive the
motivation for firing control" (added `54d39b5`), which this result feeds rather than settles.

Caveats as listed in the amendment (leg-loss game end, piloting-roll target numbers, no pilot
damage); forced withdrawal has since been decided (off in the Java runner, out of the sim).

## Wave B, oracle arm on sim `632bfc5` (written 2026-11-28, before dispatch)

The gate was re-anchored by the scoreboard retrain ([2026-11-25-scoreboard-retrain.md](2026-11-25-scoreboard-retrain.md)):
its reach arm `cnn-preta-hb-reach-sb1125__9501..9503` (deploy `66b3f73`, sim `632bfc5`, Woodland,
3M steps) reads, per seed as the mean of eval seeds 1 and 2 (1000 deterministic games each),
W 79.4 / 80.9 / 79.9 (mean **80.1**), D 9.85 / 9.9 / 9.5 (**9.7 %**), L 10.75 / 9.2 / 10.6
(**10.2 %**). D is in the middle band, so the oracle arm runs alone: the first three entries of
`configs/queue_preta_dhs_reply.yaml` (`dhs-hb-reachreply-s1..s3`, `configs/preta_dhs/hb_reachreply_s{1,2,3}.yaml`,
seeds 9501–9503), which differ from the retrain's reach configs only in `princess_reply_channels: true`
(and `aux_enemy_coef: 0.0`, the default) and the run name. They run on the same deploy, so the
retrain's reach arm is the comparison; the queue's own reach arm and the predicted-reply arm are not
run. A ceiling measurement only: the oracle stays off by default (Project Goal design rule).

Prediction: oracle 84–86 wins (gain G = oracle − reach ≈ D / 2 ≈ 5, from converted draws), draws
≤ 5 %, losses unchanged at ~10 %.

Reading rule (three-seed means of the eval-seed means, against the numbers above):
- **G ≥ 5 and every oracle seed above every reach seed (> 80.9)** → the ceiling is worth chasing on
  this pairing: the predicted-reply arm becomes an experiment (with its own same-sim reach arm if the
  deploy has moved by then).
- **G ≤ 3** → the opponent-information line is closed on this pairing (the ceiling cannot be
  separated from seed spread, and a generalizable source recovers about half of it).
- **3 < G < 5, or G ≥ 5 with overlapping seeds** → ceiling sized at G, inconclusive for the line;
  the predicted-reply arm is not run on this pairing (half of it sits under seed resolution).
- **G < −3** → the reply planes hurt training; reported and diagnosed by replay, not read as a
  ceiling.
- The win / draw / loss split is reported whatever G is: a gain that comes from losses instead of
  draws contradicts the mechanism above and is stated as such.

Runs:
- 2026-11-28 19:33 UTC: inbox file `60-preta-waveb-oracle.yaml` picked up as `runs/queue__20261128_193339`
  (box, deploy `66b3f73`); lanes `cnn-preta-hb-reachreply-dhs__9501__20261128_193340`,
  `__9502__20261128_193342`, `__9503__20261128_193345` running, ~80–86 SPS at update 2 of 616
  (~10 h at that rate; the reach arm took ~6.5 h on this deploy).
- 2026-11-29 03:50 UTC: queue drained, 9/9 ok (3 runs, 6 chained evals). Runs took 7.9–8.0 h at
  103–105 SPS, against ~6.5 h for the reach arm.

### Results (closed 2026-11-28)

Every number below comes from the eval records (`runs/<run>/evals/eval_*.json`, read through
`run_records.load_eval_records`). The reach arm's numbers were recomputed from its records as
well, not taken from the paragraph above. All 12 records match on the same points: 1000 episodes,
deterministic, `latest.pt` at step 2,996,224, eval seeds 1 and 2, no `--config`, `megamek_gym`
`66b3f73` clean, deploy-zone hash `ba2eda63870c` (passive-start cut on, no Woodland hex cut). No
record names a pathfinder form. The field arrived with the compiled-pathfinder merge `93bc1e6`,
and `66b3f73` predates it, so both arms ran the Python body.

| Run | Eval seed 1 W / D / L | Eval seed 2 W / D / L | Seed mean W / D / L | Rounds |
|---|---|---|---|---|
| oracle `cnn-preta-hb-reachreply-dhs__9501__20261128_193340` | 90.8 / 5.1 / 4.1 | 89.7 / 4.8 / 5.5 | 90.25 / 4.95 / 4.8 | 19.6 / 19.5 |
| oracle `…__9502__20261128_193342` | 88.9 / 5.4 / 5.7 | 88.8 / 5.8 / 5.4 | 88.85 / 5.6 / 5.55 | 19.6 / 19.4 |
| oracle `…__9503__20261128_193345` | 92.0 / 4.6 / 3.4 | 91.0 / 4.6 / 4.4 | 91.5 / 4.6 / 3.9 | 19.2 / 19.4 |
| **oracle, three-seed mean** | | | **90.2 / 5.05 / 4.75** | 19.5 |
| reach `cnn-preta-hb-reach-sb1125__9501__20261127_042739` | 77.9 / 10.0 / 12.1 | 80.9 / 9.7 / 9.4 | 79.4 / 9.85 / 10.75 | 22.0 / 21.6 |
| reach `…__9502__20261127_111429` | 81.9 / 9.3 / 8.8 | 79.9 / 10.5 / 9.6 | 80.9 / 9.9 / 9.2 | 22.8 / 22.5 |
| reach `…__9503__20261127_042742` | 79.1 / 10.8 / 10.1 | 80.7 / 8.2 / 11.1 | 79.9 / 9.5 / 10.6 | 22.5 / 21.0 |
| **reach, three-seed mean** | | | **80.07 / 9.75 / 10.18** | 22.1 |

**G = 90.2 − 80.07 = +10.1 wins.** The lowest oracle seed (88.85) is 7.95 above the highest
reach seed (80.9). The lowest oracle eval (88.8) is above the highest reach eval (81.9).
**Branch that fires: "G ≥ 5 and every oracle seed above every reach seed": the ceiling is worth
chasing on this pairing, and the predicted-reply arm becomes an experiment, with its own same-sim
reach arm.**

Against the prediction:
- **Wins: wrong, too low.** The prediction was 84–86 and the result is 90.2. G is twice the
  predicted ~5.
- **Draws: near.** Predicted ≤ 5 %, measured 5.05 %, so 9.75 → 5.05 (−4.7).
- **Losses: wrong.** Predicted unchanged at ~10 %, measured 10.18 → 4.75 (−5.4). The mechanism
  in the prediction, a gain made entirely from converted draws, explains less than half of G. The
  rule calls for stating this: the larger share of the gain comes from losses that the oracle
  policies no longer suffer. With Princess's reply in view, the Preta stops losing the
  close-range trades that the reach arm loses (see the wave-A reading above: "they close and
  trade"). It also finishes games faster, 19.5 rounds against 22.1. Which positions those are
  was not measured. A replay split of the reach arm's losses by range and round would answer
  it, but nothing here needed it.

**Reading under the design rule.** `princess_reply_channels` hands the policy Princess's own
deterministic reply. It is an opponent-specific oracle, so this result is a ceiling and not a
recipe candidate: knowing exactly where this opponent will be at the firing phase is worth about
+10 wins on Preta vs Hunchback / Woodland at 3M steps on sim `632bfc5`. That is above the
noise, and it shows how much opponent information a generalizable source (reach + a learned
predictor, the predicted-reply block) could recover at most. On the old double-heat-sink sim,
frozen policies recovered about half of the gap. This measurement does not say whether a
retrained predicted-reply arm recovers half of the +10 again.

**Not run, and why.** Under the rule, the next arm is predicted reply plus a same-sim reach arm.
The user decided on 2026-11-28 that a batch of sim fixes (skid rule, Princess's unmoved-enemy
estimate and `MoveToContact`, water cover / LOS, deep-water jump) lands first, followed by a full
scoreboard retrain, before any further arms. So the predicted-reply arm is a proposed BACKLOG row
for after that retrain. It needs its reach arm and, by the same reading, its oracle arm on the new
sim, because both reply blocks' planes change with the Princess ports
(`reply.predict_replies` ranks with her herding anchor; `MoveToContact` and the unmoved-enemy
estimate will change her replies again).

## Next steps

For the corrected sim, each a proposed BACKLOG row:

- Eval-only pass of the eight wave A checkpoints on the corrected sim once the rule fixes are
  deployed (which cells hold, which need a retrain), with a frozen replay of the reach arm to
  re-anchor the wave-B gate.
- Wave B (9 runs, prepared) only if that replay still shows ≥ 10 % draws.

Earlier list, kept:

1. Wave A when the box frees (director's call). It also settles whether firing control still has
   a motivating case in the sim. *(Done 2026-11-25, above.)*
2. The Trebuchet's leg sinks, the UrbanMech's head sink and stand-up heat (above): one Java trace
   each (a heated Trebuchet standing in depth-1 water; a head critical-slot table; a prone unit
   standing up), then the template / heat lines. Workstation, an hour or two.
3. Generalise `validate_unit_template` to every sim unit. It runs on the Trebuchet only, which is
   how a wrong sink type and two wrong slot tables went unseen; the bridge already reports
   everything it compares.
4. Sinks in a destroyed location: the sim keeps them, and what Java does with a blown-off
   location's mounts was not traced.
