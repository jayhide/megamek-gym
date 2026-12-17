# T-208 parity part / T-581: the gate's Java cells re-collected on the merged Java, and read

> **Bottom line** — *Parity gate rebuilt on megamek 6463b6e96d: 2 groups differ* · kind `validation` · verdict `measured`
> **Q:** Rebuilt on the merged Java, which whole-game parity groups still differ from current Java, and why?
> **A:** 13,200 Java games, all checks pass. 11 of the 12 old-Java flags vanish; 2 of 33 groups flagged: Princess Trebuchet Downtown, dual UrbanMech BF2 (LOSS -8 each), mostly Java's auto-wake get-up loop (T-361, T-800).

Date: 2026-12-16 / 17 · Status: concluded (accepted table not re-recorded: after review, on the integrated tree)
Git: megamek-gym `recollect-parity` (collection base `9f0a436`, driver pinned at `945e949`; reference built and
gate read at `f22eca2`, master `a8299a1` merged); megamek `6463b6e96d` (upstream `1ead294a6b` + RL bridge, Total
Warfare pinned; read-only)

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
(`runs/outcome_parity/gate-6463b6e96d/check_data.py`, read-only on the run directory):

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

## The reference and the gate (what was run)

- `parity_sources.json`: `6463b6e96d` added to `megamek_ok` (the old fork's three commits kept, marked), the 10 set
  entries of `javaref-6463b6e96d` listed, every old set moved to `excluded` (with the two timing samples).
  `outcome_parity.py reference build`: 61 cells, 33 groups, 13,200 Java games, every source on `6463b6e96d`; the gate
  plays 27,200 sim games. `merge_crew` is now false in every cell (every new record tells pilot from cockpit).
- The gate, `--workers 4`, compiled pathfinder built from these sources, twice on tree `f22eca2`: on the old
  reference (25,000 games, 699 s; the reading of 30bc6b6a2a again: the same 12 groups) and on the new one (27,200
  games, 683 s). Output, per-game records and the analysis scripts (`compare.py`, `split.py`, `split2.py`,
  `replay1.py`, `falls_probe.py`) in `runs/outcome_parity/gate-6463b6e96d/`.
- Verdicts against `parity_accepted.json` (still recorded on the old reference, so `MOVED` / `BRANCH` there read
  old-Java gaps): 2 BRANCH (dual UrbanMech BattleForce 2, Princess Trebuchet Downtown), 7 MOVED (dual Hunchback /
  Jenner / Preta / Trebuchet Downtown, dual Trebuchet BattleForce 2, Princess Hunchback / Preta BattleForce 2: each
  a move of the *Java* side, none flagged against the new Java), 24 ok.

## Results: every group, sim - Java in points (SE)

Old = the old fork's Java, new = `6463b6e96d`; same tree, same sim seeds (the old reference plays fewer seeds in
some cells). Gap (SE); flagged in bold (old: against the old Java, new: against the new); "Java move" = new - old
Java share (! at |z| >= 2.58).

| group | WIN gap old -> new | LOSS gap old -> new | DRAW gap old -> new | Java move (W / L / D) | verdict |
|---|---|---|---|---|---|
| dual Hunchback BF2 | -6.7 (4.6) -> -1.2 (3.0) | +4.5 (4.5) -> +2.4 (3.0) | +2.2 (2.5) -> -1.1 (1.8) | -5.2 / +2.2 / +2.9 | ok |
| dual Hunchback Downtown | +0.8 (4.3) -> -3.0 (2.9) | +2.8 (4.4) -> +1.8 (3.0) | -3.7 (4.2) -> +1.2 (2.7) | +3.5 / +0.7 / -4.2 | ok |
| dual Jenner BF2 * | +10.2 (4.5) -> +2.0 (3.1) | -11.3 (4.5) -> -2.2 (3.0) | +1.2 (1.8) -> +0.2 (1.3) | +8.6 / -9.5 / +0.9 | ok |
| dual Jenner Downtown | -2.5 (4.5) -> -7.2 (3.0) | +4.0 (4.5) -> +3.9 (3.0) | -1.5 (3.0) -> +3.4 (1.8) | +5.1 / -1.3 / -3.8 | ok |
| dual Locust BF2 | +8.7 (4.4) -> +4.8 (3.0) | -6.7 (4.6) -> -6.0 (3.1) | -2.0 (2.8) -> +1.2 (1.7) | +4.7 / -2.2 / -2.4 | ok |
| dual Locust Downtown | -1.0 (2.4) -> -2.6 (2.8) | -0.2 (2.5) -> -1.2 (2.9) | +1.2 (2.0) -> +3.8 (2.2) | +1.6 / +1.1 / -2.7 | ok |
| dual Preta BF2 | -1.3 (2.5) -> +1.4 (3.1) | +0.9 (2.5) -> -2.1 (3.1) | +0.4 (0.8) -> +0.8 (0.9) | -2.8 / +3.4 / -0.6 | ok |
| dual Preta Downtown | +7.2 (3.9) -> -1.9 (2.8) | -3.8 (4.5) -> +0.6 (3.0) | -3.3 (4.0) -> +1.2 (2.6) | +10.2 / -6.3 / -3.9 | ok |
| dual Trebuchet BF2 | +4.7 (4.6) -> +0.1 (3.1) | -5.5 (4.6) -> +0.4 (3.0) | +0.8 (1.9) -> -0.5 (1.3) | +3.8 / -4.8 / +1.0 | ok |
| dual Trebuchet Downtown | +0.8 (4.3) -> +0.0 (2.8) | +4.5 (4.5) -> -3.0 (3.0) | -5.3 (4.1) -> +3.0 (2.6) | -0.2 / +7.4 / -7.2 | ok |
| dual UrbanMech BF2 | +0.6 (2.3) -> +3.2 (2.8) | +2.0 (2.4) -> **-8.2 (3.0)** | -2.6 (2.4) -> +5.0 (2.8) | -3.6 / +10.3! / -6.8 | **flagged** |
| dual UrbanMech Downtown | -0.3 (2.3) -> -1.6 (2.8) | -1.4 (2.3) -> -1.0 (2.8) | +1.8 (2.4) -> +2.6 (3.0) | +2.1 / -0.8 / -1.2 | ok |
| dual UrbanMech Woodland | +1.7 (2.8) -> +0.5 (2.8) | +3.8 (2.7) -> +0.8 (2.8) | -5.5 (3.0) -> -1.2 (3.0) | +1.2 / +3.0 / -4.2 | ok |
| Princess Hunchback BF2 | -3.7 (3.5) -> +6.4 (2.9) | +4.2 (3.5) -> -6.9 (3.0) | -0.5 (1.3) -> +0.5 (1.0) | -10.8! / +11.7! / -0.8 | ok |
| Princess Hunchback Downtown * | +0.7 (3.1) -> -4.1 (2.7) | -6.3 (3.4) -> +3.5 (3.0) | +5.7 (2.3) -> +0.6 (2.3) | +3.1 / -9.3 / +6.2 | ok |
| Princess Hunchback Woodland | +1.2 (2.8) -> -1.5 (2.9) | -1.6 (2.9) -> -0.4 (2.9) | +0.4 (1.3) -> +1.9 (1.2) | +2.8 / -1.3 / -1.5 | ok |
| Princess Jenner BF2 | +1.2 (3.2) -> -2.5 (2.8) | -1.0 (3.3) -> +2.2 (2.9) | -0.2 (1.4) -> +0.2 (1.2) | +2.6 / -2.1 / -0.5 | ok |
| Princess Jenner BF2 park3-13 * | +8.5 (4.1) -> -1.5 (2.8) | -7.5 (4.0) -> +0.7 (2.8) | -1.0 (1.7) -> +0.8 (1.1) | +8.2 / -7.0 / -1.2 | ok |
| Princess Jenner Downtown | -4.2 (2.9) -> -3.2 (2.5) | +4.3 (3.1) -> +6.4 (2.7) | -0.2 (1.4) -> -3.1 (1.5) | -1.1 / -1.9 / +3.0 | ok |
| Princess Jenner Woodland | +1.5 (2.1) -> +0.1 (2.6) | -1.7 (2.1) -> -1.1 (2.7) | +0.1 (0.8) -> +1.0 (0.8) | +1.4 / -0.5 / -0.9 | ok |
| Princess Jenner Woodland park6-5 * | -0.2 (3.7) -> -0.5 (2.6) | -2.8 (3.6) -> +0.2 (2.4) | +3.0 (1.5) -> +0.2 (1.2) | +2.2 / -4.0 / +1.8 | ok |
| Princess Locust BF2 | +2.0 (2.6) -> +0.4 (2.2) | -2.3 (2.8) -> -2.1 (2.4) | +0.3 (1.3) -> +1.8 (1.0) | +0.8 / +0.3 / -1.1 | ok |
| Princess Locust Downtown * | **-3.8 (1.3)** -> -0.6 (2.0) | +0.0 (1.6) -> +0.5 (2.7) | **+3.8 (1.3)** -> +0.1 (2.2) | -3.6 / +0.0 / +3.6 | ok |
| Princess Locust Woodland | +0.0 (1.6) -> +2.2 (1.9) | -0.7 (1.7) -> -2.0 (2.1) | +0.7 (0.6) -> -0.2 (0.9) | -2.2 / +1.3 / +1.0 | ok |
| Princess Preta BF2 | +0.0 (3.2) -> -2.0 (2.8) | -1.2 (3.2) -> +2.9 (2.9) | +1.2 (0.9) -> -0.9 (1.0) | +1.9 / -3.9 / +2.0 | ok |
| Princess Preta Downtown * | -0.7 (2.2) -> +0.0 (1.8) | **-13.8 (3.4)** -> -1.4 (2.9) | **+14.5 (3.1)** -> +1.4 (2.8) | -0.7 / -12.5! / +13.2! | ok |
| Princess Preta Woodland * | +5.2 (2.4) -> -1.2 (2.6) | **-6.5 (2.4)** -> +1.5 (2.6) | +1.3 (0.6) -> -0.2 (0.9) | +6.5 / -8.0! / +1.5 | ok |
| Princess Trebuchet BF2 | -0.7 (3.5) -> +0.8 (3.0) | +0.5 (3.5) -> -1.4 (3.0) | +0.2 (1.4) -> +0.6 (1.2) | -2.5 / +2.7 / -0.2 | ok |
| Princess Trebuchet Downtown * | +2.7 (3.0) -> +5.2 (2.5) | **-14.7 (3.4)** -> **-8.0 (3.0)** | **+12.0 (2.6)** -> +2.8 (2.5) | -3.8 / -7.2 / +11.1! | **flagged** |
| Princess Trebuchet Woodland * | -1.0 (2.4) -> +4.5 (2.9) | +0.9 (2.4) -> -5.1 (3.0) | +0.1 (0.9) -> +0.6 (1.1) | -5.5 / +6.0 / -0.5 | ok |
| Princess UrbanMech BF2 * | -6.0 (3.1) -> +2.5 (2.5) | +1.3 (3.4) -> -5.4 (2.9) | +4.7 (2.3) -> +2.9 (2.1) | -7.5 / +5.0 / +2.5 | ok |
| Princess UrbanMech Downtown * | **-8.7 (3.2)** -> -2.5 (2.6) | **+11.8 (3.5)** -> +2.6 (3.0) | -3.2 (3.0) -> -0.1 (2.5) | -7.2 / +11.0! / -3.8 | ok |
| Princess UrbanMech Woodland * | **-6.6 (2.1)** -> +1.6 (2.5) | **+7.1 (2.4)** -> +1.2 (2.9) | -0.5 (1.7) -> -2.9 (2.2) | -8.3! / +5.9 / +2.4 | ok |

(* = one of the 12 groups flagged or moved against old Java; dual Hunchback Downtown, dual Jenner Downtown, dual
Preta Downtown, dual Trebuchet BF2 / Downtown, Princess Hunchback / Preta BF2 now print MOVED against the old table.
CAP follows DRAW in every group; per-cell rows, CAP and the panel in `gate-newref.log`, all quantities in
`compare.txt`.)

**Against the predictions.** (1) Preta / Trebuchet Downtown: the new Java caps as often (DRAW / CAP +13 / +11 points
against old Java), DRAW gaps +1.4 / +2.8: right; Trebuchet Downtown stays flagged, but on LOSS (-8.0), not on
DRAW. (2) Locust / UrbanMech Downtown, Preta / UrbanMech Woodland: not flagged, right. (3) Dual Jenner BF2: WIN gap
+2.0, right (the new Java's WIN moved +8.6, the T-212 / T-340 fire-control ports' direction). (4) The five other
MOVED groups: not flagged, right. (5) 11 of the 12 not flagged (predicted at least 9); 1 of the other 21 became
flagged (predicted 0-3). Every one of the 12 moves of 2026-12-16 was the Java side moving the same way.

## Reading the two flagged groups

**Princess Trebuchet Downtown, LOSS -8.0 (3.0); WIN +5.2, DRAW +2.8.** By ending class (pooled, sim / Java):
LOSS:pilot 0.6 / 5.8, LOSS:pushed 13.6 / 18.0, LOSS:ammo + cockpit 29.3 / 27.4 (the two backends' catch-alls for
"destroyed otherwise", T-804), the rest within 1. By the RL unit's highest pilot-hit count (`split2.py`):

| cell | RL pilot hits | games sim / Java | LOSS sim / Java (points of all games) |
|---|---|---|---|
| (8,1)/(8,16) | 0 / 1 / 2+ | 43.5 / 23.2 / 33.2 vs 36.5 / 23.5 / 40.0 | 8.5 / 5.5 / 25.8 vs 9.5 / 4.5 / 34.5 |
| (13,0)/(5,15) | 0 / 1 / 2+ | 36.0 / 21.8 / 42.2 vs 37.0 / 21.0 / 42.0 | 16.0 / 8.0 / 35.8 vs 20.5 / 10.0 / 36.5 |

- (8,1): the whole gap (-8.7 of -8.8) sits in games with 2+ RL pilot hits, where a pilot can be knocked out, and Java
  has 7 points more of them. That is T-361's shape: the bridge runs with `auto_wake_pilot` on
  (`outcome_parity.JavaLane` passes `True`, outcome_parity.py:613), so Java's RL unit with its pilot out is offered
  a get-up, plays it at IMPOSSIBLE, falls, takes a pilot hit, and with upstream's continued turn after a failed
  get-up tries again: of the 839 Java pilot deaths, 806 are in games with 3+ "getting up" rolls (either unit) and
  296 lost 3+ hits in their last round. RL-client units die of pilot hits in 4.7 % of Princess games and 4.1 % of
  dual sides; Princess's own units (no auto-wake) in 0.5 %; the sim's units in 1.2 % (RL, both arms) and 0.5 %
  (Princess). The sim's RL unit lies prone instead (6.8 prone rounds in its
  pilot-hit games against Java's 3.8).
- (13,0): the gap (-7.2) sits in games without a pilot hit (-4.5) and is pushes: the RL unit skids off the board
  from that start in 16.8 % of sim games and 24.5 % of Java's (round 1 alone: 11.8 / 16.0). Its first move is a run
  with a turn on pavement; which runs the RL list carries and whether their path rolls the skid are T-741 (the RL
  list from Java's step search on Downtown, "~2,900 path / probability residues") and T-157.
- Explained by known lines, by size: T-361 about -4.4 pooled, the (13,0) pushes about -2.3 to -3.9 pooled.

**Dual UrbanMech BattleForce 2, LOSS -8.2 (3.0), from (0,0)/(7,16): -12.0; WIN +3.2, DRAW +5.0.** The Java side moved
(LOSS +10.3 against the old Java, z 3.3), the sim did not (its old-reference gap was +2.0).

| cell | RL pilot hits | games sim / Java | LOSS sim / Java |
|---|---|---|---|
| (0,0)/(7,16) | 0 / 1 / 2+ | 64.5 / 14.8 / 20.8 vs 56.0 / 17.5 / 26.5 | 12.2 / 3.0 / 16.2 vs 12.0 / 8.0 / 23.5 |
| (8,1)/(8,16) | 0 / 1 / 2+ | 58.5 / 12.8 / 28.8 vs 54.5 / 15.5 / 30.0 | 12.8 / 3.5 / 23.8 vs 13.0 / 4.0 / 27.5 |

- Games without an RL pilot hit agree (+0.2, -0.2). The 2+ bucket (-7.3, -3.7: T-361's shape, about -5.5 pooled) is
  the larger part; the 1-hit bucket of (0,0) (-5.0, about 2.4 SE) and Java's 8.5 points more games with any RL pilot
  hit there (2.0 SE) are not T-361's: a get-up loop needs a pilot already out. Rounds 22.3 / 20.5; RL falls 0.52 /
  0.57, heat and ammunition panel rows within noise.
- Reading: partly T-361 (up to ~5.5), about 3 points unexplained (T-801).

## Unflagged differences found on the way (ranked by size)

1. **Dual-arm opponent falls** (T-802): the sim's scripted opponent falls less than Java's second RL client in 22 of
   27 dual cells (summed z -12.9; dual Jenner Downtown (8,1): 0.84 vs 1.30 a game), while the RL side's falls agree
   everywhere (summed z +0.5). Not a counting artifact alone: 100 sim games of that cell (`falls_probe.py`) have
   1.41 fall events for the opponent against 1.66 for the RL unit, and 0.83 / 1.23 prone transitions at the RL's
   turn (the record's measure); Java's opponent shows 1.30 against its RL unit's 1.18. Both sides choose from the
   same enumerator (`enumerate_moves`) with the same policy code, so the difference is in what happens to the
   opponent's move. No outcome group is flagged by it.
2. **Hunchback Downtown first-move skid-offs from (13,0)** (T-803): 11.5 % (Princess) / 13.2 % (dual) of sim games
   end in round 1 with the RL Hunchback skidded off the board, none of Java's 200 + 200 (nor of the old Java's
   150 + 75); the same start gives the Trebuchet 11.8 / 16.0 and the Princess Locust (11,1) 12.0 / 27.0. Masked in
   the groups by the other start pair. RL list / path identity on pavement (T-741, T-157) is the likeliest owner.
3. **Ending labels** (T-804): a destroyed unit without another cause is `cockpit` in the sim (`end_cause`'s sim
   branch) and `ammo` in Java (its Java branch). On Downtown that class is mostly a unit crushed in its basement
   when the building collapses (310 of the 332 sim RL "cockpit" losses there followed a skid into a building): sim
   LOSS:cockpit 5-7 % against Java's ~0.3 % on Preta / Trebuchet Downtown, Java LOSS:ammo 6.5 % for the Preta, which
   carries no ammunition. Outcome shares are unaffected; ending comparisons are misread.

## Conclusion

The re-collected reference is sound (every check of the plan passes) and replaces the old fork's cell for cell.
Against current Java, the sim plays 31 of the 33 groups within the gate's thresholds; every move the integrated
tree showed against the old Java was Java's own change, followed by the ports. The two flagged groups are
mostly T-361 (a harness setting of the Java side: auto-wake, which the user decided to turn off by default) plus,
on Downtown's (13,0) start, the RL list on pavement (T-741 / T-157). About 3 points of dual UrbanMech BF2's
LOSS gap are unexplained.
The nearest unflagged group of the same kind, the Java side moving and the sim not: Princess Hunchback BF2 (Java
WIN -10.8, z 2.9; sim gap now +6.4, z 2.2); to watch on the re-collection with auto-wake off (T-800).

What the coming branches can change:
- **t741-step-search** (the RL unit's legal moves on Downtown): every Downtown cell's sim side. Most exposed:
  the Trebuchet Downtown reading (its (13,0) push part), T-803 (the Hunchback's first-move skids), and the
  ending-class rows on Downtown. Not the dual UrbanMech BF2 reading (BattleForce 2).
- **T-012** (play the round out after a movement-phase kill): turns sim WIN / LOSS into DRAW where the survivor dies
  in the rest of the round; in 1v1 nothing is left to shoot it, so only its own move (a skid off, a fall) or heat
  can, which is common only on Downtown's pavement. It can lower the sim's LOSS / WIN on Downtown by a point or two,
  which would widen Trebuchet Downtown's LOSS gap, not close it.
- **T-361 / T-800** (auto-wake off on the Java side): the reference itself; both flagged readings depend on it.

## Next steps

1. After review, on the integrated tree: `outcome_parity.py gate --record --causes` with the two flagged groups'
   causes (T-581). Until then `test_parity_gate.py::TestCheckedIn::test_accepted_table_covers_the_reference_and_names_every_known_gap`
   fails by design (the accepted table names the old reference's sha256).
2. T-800: the Java side of the gate with `auto_wake_pilot` off (T-361's decision), then re-collect: first the two
   flagged groups (1,200 games, ~45 min at 4 lanes), the rest when the 8 h are free; rebuild, re-read.
3. T-801 / T-802 / T-803 / T-804 as ranked above.

## Not done

- No `--record` (by instruction). No JVM was started: the Java side is the stored collection only. No sim rule changed.
- T-361's mechanism in the flagged groups is shown by its signature in the stored records (pilot deaths by side and
  controller, get-up rolls, the 2+-hit bucket, prone rounds), not by a Java game replayed with auto-wake off.
