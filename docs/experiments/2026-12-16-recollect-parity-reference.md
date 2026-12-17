# T-208 parity part: re-collecting the parity gate's Java cells on the merged Java

> **Bottom line** — *T-208 parity: the gate's 61 Java cells re-collected on 6463b6e96d* · kind `validation` · verdict `in-progress`
> **Q:** Can the whole-game parity gate's Java reference be rebuilt on megamek 6463b6e96d, at a resolution that serves the gate, in one unattended run?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress (collection running)
Git: megamek-gym `recollect-parity` (base `9f0a436`), driver pinned at `945e949`; megamek `6463b6e96d` (upstream `1ead294a6b` + RL bridge, Total Warfare pinned; read-only during the run)

## Why

`tools/validation/parity_reference.json` (built 2026-11-28) summarises 13,100 Java games from the old fork
(`d395ccd52c`, `81194c0c13`, `ce1c938d5f`); the "25,000 games" quoted for it elsewhere is the gate's sim side.
The sim now follows the merged upstream Java, so the gate flags 12 groups it cannot judge (T-581; the list is
in [P4](2026-12-16-recollect-p4-fire-melee-sets.md) "Parity gate"). This entry re-collects every cell of the
reference on the merged Java. Building the reference, re-recording the accepted table and judging the groups
are not part of it.

## Cells and counts

The cells are exactly the 61 of today's reference (arm, unit mirror, board, start pair, policy, round cap 40,
epsilon 0.2, standoff drawn per seed), read from `parity_reference.json`. 33 groups: Princess on Woodland (6 units,
start pair (8,1)/(8,16)), BattleForce 2 and Downtown (two pairs each: (8,1)/(8,16) and (0,0)/(7,16) on BattleForce 2,
(13,0)/(5,15) on Downtown; no Locust Downtown on those, it has its own four pairs), the two parking cells, and the
dual arm on the same boards (Woodland: UrbanMech only).

**Games per cell.** The gate pools a group's start pairs with equal weights and flags a quantity at |z| >= 2.58
and |gap| >= 3 points; the sim plays 2 x the Java count per cell, clamped to [300, 800]. For a share near 50 %
the standard error of a group's gap is `50 * sqrt((1/n_java + 1/n_sim) / k)` points (k start pairs). The old
counts grew by history: from 1.8 points (Locust Downtown, 4 x 300) to 4.6 (most dual groups, 2 x 75), so the gate's
smallest flaggable gap ranged from 4.6 to 11.8 points. The new counts give every group the same resolution:

| starts in the group | Java games per cell | sim games per cell | SE of a 50 % gap |
|---|---|---|---|
| 1 (Woodland, parking cells, dual Woodland) | 400 | 800 | 3.1 points |
| 2 (BattleForce 2, Downtown) | 200 | 400 | 3.1 points |
| 4 (Locust Downtown) | 100 | 300 | 2.9 points |

13,200 Java games instead of 13,100, the same JVM time; the smallest flaggable gap of a 50 % share becomes 7.5-7.9
points everywhere. 21 groups gain resolution (every two-pair group that had 75 or 150 a pair, the parking cells),
3 keep it, 9 lose some (Woodland Princess Jenner, Locust, Trebuchet, UrbanMech 2.5 -> 3.1; Locust Downtown, both
arms, 1.8 / 2.5 -> 2.9; dual Preta BattleForce 2, UrbanMech BattleForce 2 and Downtown 2.5 -> 3.1). The MOVED rule (a gap moved >= 5 points against the accepted table) compares two sim runs on
the same seeds against the same Java reference, so it does not depend on the Java count. The gate's sim side
grows from 25,000 to 27,200 games (+9 % gate time). Option "max(old, new) per cell" (every group at least as fine
as before) would cost 16,600 games, 10.7 h: not taken.

**Order** (a partial collection is useful): the 12 flagged groups first (BRANCH, then MOVED), then the rest by
name. Cumulative wall time at 4 lanes, from the sample's time model below and each cell's old mean game length:

| # | group | starts | old / start | new | SE old -> new | mean rounds | h | cum. h |
|---|---|---|---|---|---|---|---|---|
| 1* | `princess__locust_v_locust__citydowntown` | 4 | 300 | 100 | 1.8 -> 2.9 | 15.1 | 0.27 | 0.27 |
| 2* | `princess__preta_v_preta__citydowntown` | 2 | 150 | 200 | 3.5 -> 3.1 | 20.1 | 0.34 | 0.62 |
| 3* | `princess__trebuchet_v_trebuchet__citydowntown` | 2 | 150 | 200 | 3.5 -> 3.1 | 12.1 | 0.23 | 0.85 |
| 4* | `princess__urbanmech_v_urbanmech__citydowntown` | 2 | 150 | 200 | 3.5 -> 3.1 | 19.7 | 0.34 | 1.19 |
| 5* | `princess__preta_v_preta__woodland` | 1 | 400 | 400 | 3.1 -> 3.1 | 13.5 | 0.25 | 1.44 |
| 6* | `princess__urbanmech_v_urbanmech__woodland` | 1 | 850 | 400 | 2.5 -> 3.1 | 15.7 | 0.28 | 1.72 |
| 7* | `dual__jenner_v_jenner__battleforce2` | 2 | 75 | 200 | 4.6 -> 3.1 | 14.0 | 0.26 | 1.98 |
| 8* | `princess__hunchback_v_hunchback__citydowntown` | 2 | 150 | 200 | 3.5 -> 3.1 | 11.3 | 0.22 | 2.21 |
| 9* | `princess__jenner_v_jenner__battleforce2__park3-13` | 1 | 200 | 400 | 4.3 -> 3.1 | 7.9 | 0.18 | 2.38 |
| 10* | `princess__jenner_v_jenner__woodland__park6-5` | 1 | 200 | 400 | 4.3 -> 3.1 | 7.0 | 0.16 | 2.55 |
| 11* | `princess__trebuchet_v_trebuchet__woodland` | 1 | 850 | 400 | 2.5 -> 3.1 | 7.5 | 0.17 | 2.72 |
| 12* | `princess__urbanmech_v_urbanmech__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 14.5 | 0.27 | 2.99 |
| 13 | `dual__hunchback_v_hunchback__battleforce2` | 2 | 75 | 200 | 4.6 -> 3.1 | 12.8 | 0.24 | 3.23 |
| 14 | `dual__hunchback_v_hunchback__citydowntown` | 2 | 75 | 200 | 4.6 -> 3.1 | 19.4 | 0.33 | 3.56 |
| 15 | `dual__jenner_v_jenner__citydowntown` | 2 | 75 | 200 | 4.6 -> 3.1 | 15.0 | 0.27 | 3.84 |
| 16 | `dual__locust_v_locust__battleforce2` | 2 | 75 | 200 | 4.6 -> 3.1 | 18.2 | 0.32 | 4.15 |
| 17 | `dual__locust_v_locust__citydowntown` | 4 | 150 | 100 | 2.5 -> 2.9 | 15.2 | 0.28 | 4.43 |
| 18 | `dual__preta_v_preta__battleforce2` | 2 | 300 | 200 | 2.5 -> 3.1 | 15.0 | 0.27 | 4.70 |
| 19 | `dual__preta_v_preta__citydowntown` | 2 | 75 | 200 | 4.6 -> 3.1 | 19.0 | 0.33 | 5.03 |
| 20 | `dual__trebuchet_v_trebuchet__battleforce2` | 2 | 75 | 200 | 4.6 -> 3.1 | 9.9 | 0.20 | 5.24 |
| 21 | `dual__trebuchet_v_trebuchet__citydowntown` | 2 | 75 | 200 | 4.6 -> 3.1 | 17.8 | 0.31 | 5.55 |
| 22 | `dual__urbanmech_v_urbanmech__battleforce2` | 2 | 300 | 200 | 2.5 -> 3.1 | 21.3 | 0.36 | 5.91 |
| 23 | `dual__urbanmech_v_urbanmech__citydowntown` | 2 | 300 | 200 | 2.5 -> 3.1 | 24.1 | 0.40 | 6.30 |
| 24 | `dual__urbanmech_v_urbanmech__woodland` | 1 | 400 | 400 | 3.1 -> 3.1 | 25.0 | 0.41 | 6.71 |
| 25 | `princess__hunchback_v_hunchback__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 7.7 | 0.17 | 6.89 |
| 26 | `princess__hunchback_v_hunchback__woodland` | 1 | 400 | 400 | 3.1 -> 3.1 | 8.5 | 0.18 | 7.07 |
| 27 | `princess__jenner_v_jenner__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 8.8 | 0.19 | 7.26 |
| 28 | `princess__jenner_v_jenner__citydowntown` | 2 | 150 | 200 | 3.5 -> 3.1 | 9.4 | 0.20 | 7.46 |
| 29 | `princess__jenner_v_jenner__woodland` | 1 | 850 | 400 | 2.5 -> 3.1 | 8.2 | 0.18 | 7.64 |
| 30 | `princess__locust_v_locust__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 13.4 | 0.25 | 7.89 |
| 31 | `princess__locust_v_locust__woodland` | 1 | 850 | 400 | 2.5 -> 3.1 | 12.1 | 0.23 | 8.12 |
| 32 | `princess__preta_v_preta__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 11.7 | 0.23 | 8.35 |
| 33 | `princess__trebuchet_v_trebuchet__battleforce2` | 2 | 150 | 200 | 3.5 -> 3.1 | 7.0 | 0.16 | 8.51 |

(* = flagged on the integrated tree. "old / start": the reference's Java games per start pair; the Woodland 850s
merged two old sets.)

## Timing sample

96 games on megamek `6463b6e96d`, 4 lanes, through the driver below (`runs/outcome_parity/javaref-6463b6e96d-sample`,
6 cells x 8 seeds; `...-sample2`, 3 cells x 16 seeds with a JVM every 3 games, in two starts). 48 games took 147 s wall,
about 1,100 games an hour; a game costs 2.25 s + 0.49 s per round on a lane, a JVM start 4.9 s (least squares
over the 48). Extrapolated per cell from the old mean game length: 8.5 h for the 13,200 games at 4 lanes,
the 12 flagged groups in the first 3.0 h. The lanes use about 6.5 cores at 4 JVMs (Princess and the fire
proxy are multi-threaded); a busier workstation stretches the estimate.

## What every record carries (checked on the sample)

- **Commit**: each set directory's `meta.json` holds an `outcome_parity.py run` argv per arm (the form `reference
  build` parses: board, start pair, round cap, epsilon, policy, no `--java-forced-withdrawal`) with
  `megamek_git` `6463b6e96d`, the driver's pinned commit and `forced_withdrawal: false`; the driver refuses to
  start unless `../megamek` is at `6463b6e96d`. `parity_gate.build_reference` on a scratch sources file naming the
  sample2 sets (with `6463b6e96d` in `megamek_ok`) built all three cells (seeds 0-15, one game per policy seed).
- **Rules system**: every record's `jvm_check.tw_game_start` counts the JVM log's `[rl-rules] game start: Total
  Warfare` lines in that game's segment: 1 in all 96 (the runner halts the JVM with exit 3 otherwise).
- **Withdrawal off**: `jvm_check.withdrawal_off_lines` counts Princess's "Forced withdrawal turned off" honor-check
  lines (every phase she ends; added after the samples, read on the main run's first games: see "Started"). The
  JVM is launched with the runner's `forcedWithdrawal` argument false, as `JavaLane` always did.
- **A fresh Princess every game on a reused JVM**: `jvm_check.princess_joined` counts the server's "Princess
  connected from" lines in the game's segment: 1 in every Princess game (on the 2nd and 3rd game of a JVM too), 0 in
  dual games. A capped game (round 40) makes the runner tear the server down and build a new one, so the next game's
  Princess joins a new server instead of through `[persistent] New Princess`; the first sample's check counted only
  the latter and flagged one such game, now fixed.
- **Resume**: sample2 was stopped after 8 seeds per cell, a partial line appended to one file, and restarted: the
  partial line was cut, seeds 0-7 skipped, 8-15 played.

## The run

- **Driver**: `tools/validation/parity_recollect.py` (`plan` / `run` / `status`), commit `945e949` on
  `recollect-parity`. It plays with `outcome_parity.JavaLane` (same policy and record as `outcome_parity.py run`),
  appends each game to its cell's file at once (fsynced), skips stored seeds on restart, keeps the lanes busy across
  cell boundaries, starts a new JVM every 25 games (its debug-level log reaches ~40 MB a long game) and moves each
  JVM's log, gzipped, to `jvm_logs/`. A failed seed (4 attempts) is logged and left for the next start.
- **Pinned code**: `runs/outcome_parity/javaref-6463b6e96d/code-945e949/` (`git archive 945e949`, read-only;
  `PINNED_COMMIT` inside), run with the main checkout's venv interpreter and `PYTHONPATH` set to that directory.
- **Records**: `runs/outcome_parity/javaref-6463b6e96d/<board>[-parkX-Y]/rl<a>-<b>_opp<c>-<d>/<cell>__java.jsonl`
  with `meta.json`; plan in `plan.json` / `plan.txt`, progress in `progress.log`, driver stdout in `driver.out`.
- **Job**: a workstation job (label `recollect-parity`, cap 5 GB = 1 + 1 per lane), 4 lanes, ports from a leased block.

Check: `cd runs/outcome_parity/javaref-6463b6e96d && PYTHONPATH=$PWD/code-945e949 <venv>/bin/python
code-945e949/tools/validation/parity_recollect.py status --out .` (per group done / planned) and `tail progress.log`.
Stop: `poetry run python ws.py stop recollect-parity` (SIGTERM; the games in flight are dropped). Resume: the same
start command, `runs/outcome_parity/javaref-6463b6e96d/start.sh [lanes]` (default 4 lanes).

## Started

15:10 on 2026-12-16, 4 lanes, job `recollect-parity` (5 GB cap, 3.1 GB peak in the first minutes, 4 JVM slots, ports
20000-20003). First 5 minutes: 131 games, 1,560 an hour (Locust Downtown, predicted 1,480 for that cell), no failed
game, every `jvm_check` ok, forced-withdrawal-off lines in all 145 games then stored. Expected: the 12 flagged groups
by about 18:10, everything by about 23:40 on an otherwise quiet workstation.

## Finished: the data checks (23:16, before any use)

13,200 / 13,200 games in 8.09 h, `progress.log` without a FAILED line, 0 jvm-check failures. Checked over every record
(`scratchpad/parity/check_data.py`, read-only on the run directory):

- **Games per cell**: all 61 cells hold exactly seeds 0..N-1 of `plan.json`'s count (400 / 200 / 100), no seed twice
  in a file, no `error` record, every record `backend` java.
- **Commit and switches**: all 16 `meta.json` runs say megamek `6463b6e96d`, driver `945e949`, `forced_withdrawal`
  false, "Total Warfare", no `--java-forced-withdrawal` in an argv; every record's `jvm_check` ok with
  `tw_game_start` 1, `princess_joined` 1 in all 9,600 Princess games and 0 in all 3,600 dual games, a
  forced-withdrawal-off line in every Princess game; every `collected` stamp inside 15:10-23:17 of 2026-12-16.
- **Terminal outcomes**: outcomes WIN 4,367 / LOSS 7,155 / DRAW 1,678, `reported_outcome` equal to `outcome` in all;
  1,513 capped games, all ending in round 40 (as the old Java's capped games); every uncapped WIN has the opponent
  out and the RL unit alive, every LOSS the reverse, every uncapped DRAW both out.
- **Repeated game contents**: 307 records share their whole trace / sides / rolls with another seed of the same
  file, 271 of them one-round games: the RL unit running from (13,0) on Downtown, failing its pavement PSR and
  skidding off the board (`pushed`), the same in old Java (`destroyed_other` there: 8-25 per old cell); 14 are
  capped games without a shot. Not copies: 5 contents repeat across files (Princess and dual arm, same skid).

## How a group is judged (written before the gate ran on the new reference)

- The gate's own rule, unchanged: per group and quantity (WIN / LOSS / DRAW / CAP) the gap sim - Java in points,
  start pairs pooled with equal weights, **flagged** at |z| >= 2.58 and |gap| >= 3; MOVED at |gap - accepted| >= 5.
  The verdicts against `parity_accepted.json` stay old-Java readings until it is re-recorded (not here): what this
  entry reads is the flag against the **new** Java.
- Uncertainty: the SE of a gap is |gap| / |z| (the gate's variance); a Java move (new - old Java share) has
  SE sqrt(var_old + var_new) and counts at |z| >= 2.58.
- Both references are read on the same tree and the same sim seeds (the gate run twice, `--out` kept; the old one
  only for this comparison).
- A group flagged against the new Java is **explained** only when an open `docs/TODO.md` line names a mechanism, the
  per-game quantities (ending class, rounds, falls, pushes off the board, damage before the last round) put the
  difference where that mechanism acts, and the size it could move is at least the gap; otherwise
  **unexplained**, ranked by size.

**Predictions** (from the old-Java gate on 30bc6b6a2a and the cause recorded for each move: the sim's Princess /
fire-control ports follow the new Java, so the new Java should have moved the same way):

1. Princess Downtown Preta and Trebuchet (DRAW / CAP +12 to +15 against old Java): the new Java caps more often
   too; DRAW / CAP gaps fall below 7 points. Of all 12, these two are the likeliest to stay flagged (Downtown has
   the open RL-list gaps T-741 / T-008 / T-234).
2. Princess Downtown Locust, UrbanMech; Woodland Preta, UrbanMech: not flagged.
3. Dual Jenner BattleForce 2 (WIN +10.2): the new Java's fire control has T-212 / T-340 too; WIN gap below 5, not
   flagged.
4. The other five MOVED groups (Downtown Hunchback, both parking cells, Woodland Trebuchet, BattleForce 2 UrbanMech):
   not flagged.
5. Overall: at least 9 of the 12 not flagged against the new Java; 0 to 3 of the other 21 groups become flagged
   (upstream Princess changes not ported yet, T-330..T-340 open lines).

## Next (not in this entry's scope)

1. When `status` shows 13,200 / 13,200 and `progress.log` no FAILED line (otherwise restart to fill the gaps):
   `parity_sources.json` gets `6463b6e96d` in `megamek_ok` and the new set directories in `sets` (one per
   board / start pair / policy, arms and units from `plan.json`); the old sets move to `excluded` (old Java). Do not
   list old and new sets together: the first set listed wins per seed, so a cell would mix old- and new-Java games.
   A partial reference (the 12 flagged groups only) is possible by listing only their units per set.
2. `outcome_parity.py reference build`, then, on a tree with the bridge port merged, the gate and, after review,
   `gate --record --causes` (T-581).
