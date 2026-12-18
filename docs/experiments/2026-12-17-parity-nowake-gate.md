# T-581 / T-800: the parity gate on the auto-wake-off reference, sim on master

> **Bottom line** — *Parity gate on the auto-wake-off Java reference* · kind `validation` · verdict `measured`
> **Q:** Does the sim on master play the same games as megamek 6463b6e96d over the whole-game gate, every Java cell re-collected with auto-wake off?
> **A:** Yes, within chance: 0 of 33 groups flagged (2 before), Princess arm mean gap at its chance value. 3 dual groups stay 5-6 points off at z 2.2-2.5 on 5,000 sim games: unresolved, Java-limited.

Date: 2026-12-17 · Status: concluded (accepted table not re-recorded: after review)
Git: megamek-gym `parity-nowake` (`t361-auto-wake-off` `52176fd` + master `e51e6d7` merged, `77f5fa9`); megamek
`6463b6e96d` (read-only, no compile)

## Why

The gate's Java side was re-collected on megamek 6463b6e96d with the bridge's `autoWakePilot` on
([2026-12-16](2026-12-16-recollect-parity-reference.md): 31 of 33 groups agree); the two flagged groups closed with it
off ([auto-wake entry](2026-12-17-auto-wake-off-parity.md)), and all 13,200 games were collected again without it
(`runs/outcome_parity/javaref-6463b6e96d-nowake/`, finished 07:38 today). Since that reading master gained the T-741
step search (Downtown RL list), T-012 (a round with a movement-phase kill played out), T-880 (start facings and a
deployment roll: every seeded game's dice move) and the TMM 18+ hexes fix. This entry rebuilds the reference from
the new sets, runs the gate on master's sim and judges every group. It decides whether the sim is ready for the
retrain. No sim rule is changed here; `--record` is left for after review.

## The merge (branch `parity-nowake`)

`t361-auto-wake-off` with master merged: three conflicted files, all documentation.

- `docs/TODO.md`, block 1: T-208 from the branch (parity re-collected; "passive starts" left out of its *Next*,
  done by P6 on master, and the line's budget); T-581 and T-800 from the branch; T-070, T-790, T-073 from master (rewritten there); T-012 and T-741 dropped
  (closed on master). Block 2: the branch's T-820, T-821, T-802, T-803, T-804 and master's T-881 to T-885; T-361
  dropped (closed on the branch).
- `docs/sim-status.md`: master's Jump and Sprint rows (T-764, T-765), the branch's Prone row (auto-wake off).
- `docs/experiments/README.md`: master's, regenerated (`experiment_index.py build`).
- Code merged without conflict; the branch's sim change is a docstring (`game_movement.py`). One follow-on fix:
  master's `tests/test_round_end.py` docstring cited `docs/TODO.md T-361`, which the branch closed (tracking test);
  it now says the stay is Java's without auto-wake. `SUMMARY.md` came out of the merge over its 30 KB budget (both
  sides added a line); three claims of its validation section were tightened with this entry's edit. Compiled pathfinder:
  the main checkout's `.so`, same fingerprint (`01c7b9d4...`). `game_hash.py check`: both references IDENTICAL
  (320 + 88 games), as expected for a Java-side option.

## Data checks on the re-collected set (before any use)

`runs/outcome_parity/gate-nowake/check_data.py` (the 2026-12-16 checks plus the auto-wake fields), read-only:

- 13,200 / 13,200 games of `plan.json`, each cell exactly seeds 0..N-1, no error record, every record `backend`
  java and `java_auto_wake_pilot` false; all 32 `meta.json` runs megamek `6463b6e96d`, driver `021c382`,
  `forced_withdrawal` false, Total Warfare, `auto_wake_pilot` false; every `collected` stamp inside 00:12-07:38.
- WIN 4,359 / LOSS 7,017 / DRAW 1,824, `reported_outcome` = `outcome` in all; 1,654 capped, all in round 40;
  every uncapped WIN / LOSS / DRAW has the ending its outcome needs.
- `jvm_check`: `tw_game_start` 1 everywhere, a withdrawal-off line in every Princess game, `princess_joined` 1
  in 7,999 of 8,000 Princess games and 0 in all 5,200 dual games (the 2026-12-16 entry's "9,600 / 3,600" split
  was miscounted: 8,000 / 5,200 is the plan's), one flagged record (below).
- Repeated game contents: 175 records in 60 groups, 167 of them one-round games (the RL unit skidding off from
  Downtown (13,0) and the like), 8 two- and three-round push games; none across files.

**The flagged game** (`princess__urbanmech_v_urbanmech__woodland__rl8-1_opp8-16` seed 36, lane 1, 11th game
of JVM `lane1_jvm019`, `princess_joined` 2). Read from the JVM log (`jvm_logs/lane1_jvm019_1797501381.log.gz`):
the game before it (seed 30, the JVM's 10th) reached round 40, so the runner tore the server down and built a new
one; the first Princess client's `sendPlayerInfo` threw a `ConcurrentModificationException` while serializing
(`RLGameRunner.connectPrincess`, RLGameRunner.java:888) and dropped the connection; the server removed that
player in the lobby (`s: removed player Princess`, 01:54:12.094), and the runner's documented retry
(RLGameRunner.java:864-910: "about 1 connect in 250" throws so; the server's copy of the settings is checked and
the connect repeated) connected a new Princess 2 s later, with forced withdrawal off. The game started after
that with two players and two units; one Princess played it: 392 Princess phase-change lines against the RL
client's 391, the extra one the dead client's own UNKNOWN -> LOUNGE. 40 withdrawal-off lines, no other error than the
harmless `UPDATE_INDUSTRIAL_ELEVATORS` line every game prints; capped DRAW in round 40, 19.0 s. The next two games of
that JVM (12th, 13th, both after a capped game too) joined one Princess each. The retry happened once in the whole
collection (`zgrep` of all 639 JVM logs for the warning and the exception: this log only). **Not tainted**:
the record stays as it is and nothing is replaced. A replay would not have been a check: the Java dice are
unseeded in this harness (`JavaLane` passes no `rngSeed`), so the same policy seed plays another game.

## How a group is judged (written before the gate ran on this reference)

What was read before writing this: the Java records only (shares per group, auto-wake on vs off:
`gate-nowake/java_move.py`, below), and the readings already in the two earlier entries. No sim record on
this tree and no gate output on the new reference.

**Flag.** The gate's own rule, unchanged: per group and quantity (WIN / LOSS / DRAW / CAP), start pairs pooled with
equal weights, flagged at |z| >= 2.58 and |gap| >= 3 points. Across 33 groups x 3 free quantities (about 100
tests, CAP follows DRAW) chance alone flags about 1 (0 to 3) quantity per run, so one flag is not evidence.

**Real or noise, for a flagged quantity and for a "watch" one (|z| >= 2.0).** The gate's 400-800 sim games are as
noisy as Java's ([T-880](2026-12-17-deploy-facings.md): a 300-game cell moves 4-8 points between two dice streams).
Every such group is replayed in the sim at **5,000 games per start pair** on seeds disjoint from the gate's
(100,000 and up), same tree, same cells. With that sample the sim's SE is about 0.7 points per pair and the gap's
SE is Java's alone (2.5-3.5 per pair).

- **Real**: the large-sample gap has |z| >= 2.58 and |gap| >= 3. Within that, |z| >= 3.5 (the family-wise 5 %
  bound for about 100 tests) is real beyond the family's chance; 2.58-3.5 is real by the gate's per-test rule but
  a size chance alone gives once per gate run: reported with the Java games that would decide it.
- **Noise**: the large-sample gap has |z| < 2.0, or |gap| < 3: the gate's flag was the sim's sample.
- **Unresolved**: in between; the bound on its size is reported, with the Java games that would decide it.
- A real one is followed to a plausible cause (ending classes, rounds, falls, pushes, pilot hits, per start pair)
  with its size in games and the cheapest confirming test; no sim rule is changed.

**MOVED / BRANCH** are read against `parity_accepted.json`, still recorded 2026-12-06 on the old fork's reference.
Each moved quantity's move (gap now - accepted gap) is split into the Java move (this reference's share - the
accepted table's Java share) and the sim move (this tree's share - the accepted table's sim share). A group whose
quantities are not flagged against this reference is **the reference change** when the Java move carries most of it,
**the sim rules since 2026-12-06** when the sim move does (named by branch: T-880's dice and facings, T-741, T-012,
the Princess ports of 2026-12-16), and both when both do; that is its proposed `--causes` text. A BRANCH into
flagged (A -> B) is judged by the flag rule above; a BRANCH out of flagged (B -> A) is the reference change.

**Panel rows** (25 scalars a cell at |z| >= 3.29, about 1.4 flags by chance over 61 cells): a row that flags in
3 or more cells with one sign is systematic, followed to a cause or a TODO line; an isolated flag in a cell that
the 5,000-game replay covers is rechecked there; any other isolated flag is reported as consistent with chance.

**Summary statistics reported** (new reference, and the same tree against the 2026-12-16 reference): the
distribution of z over groups and over cells for WIN / LOSS / DRAW against N(0,1) (share at |z| >= 2 against
4.6 %, sum of z^2 against its degrees of freedom), and mean and largest |gap| per arm and board.

## Predictions (committed before the gate ran)

**Java's own move, auto-wake on -> off** (records only, `gate-nowake/java_move.py`, `java_move.json`): RL pilot
deaths fall in every group (to 0.0-2.8 %, from up to 11.5 %); Java LOSS falls by 2-6 points in most Princess
groups, 10.5-11.8 in dual Trebuchet Downtown and dual UrbanMech BF2; DRAW / CAP rise 6.5-7 in dual Hunchback
Downtown and dual UrbanMech Woodland; Java WIN falls 5-8.5 in Princess Hunchback Woodland, Jenner BF2 and dual
Trebuchet BF2 (each |z| < 2.58 but pilot deaths). The sim moves since the 2026-12-16 reading: T-880 (Hunchback
Downtown (13,0) LOSS about -11 in both arms, plus new dice everywhere: +-2.5 points a group at random), T-012 and
T-741 (Downtown only, small). Predicted gap = 2026-12-16 gap - Java move + known sim move:

1. **Flagged (0 to 3 quantities, most likely 1-2):** dual Trebuchet Downtown LOSS (about +7.5, z about 2.5) and
   dual UrbanMech Woodland DRAW / CAP (about -8, z about 2.6) are the likeliest; then dual Locust BF2 WIN (+6.6),
   dual Trebuchet BF2 WIN (+5.6), dual Hunchback BF2 WIN / LOSS (-5.4 / +5.4), Princess Hunchback Woodland WIN / LOSS
   (+5 / -5), Princess Trebuchet Woodland LOSS (-4.6). Every Princess Downtown group, including Hunchback Downtown
   (LOSS about -2.6 after T-880), and both groups closed by the auto-wake entry stay unflagged.
2. **Real by the 5,000-game rule:** at most one of the flagged ones; the dual arm ones are the likelier (the sim's
   scripted dual opponent falls less than Java's second RL client, T-802, and a knocked-out dual opponent now
   stands in Java).
3. **Distribution:** the share of group quantities at |z| >= 2 about 6-10 % (chance 4.6 %), sum of LOSS z^2 over
   the 33 groups 30-50 (33 by chance): close to chance with a mild excess. Mean |gap| per arm 2.5-3.5 points,
   below the 2026-12-16 reading's.
4. **Panel:** fire range (mean) flags again in about 10 cells, the sim's shorter (it flagged in 12 on the
   2026-12-16 reading, no TODO line names it); opp falls in about 5 dual cells (T-802); RL prone rounds at Trebuchet
   Downtown (13,0) (T-820); a few heat rows. Few or no others.
5. **T-803** (the RL Hunchback skids off the board in round 1 from Downtown (13,0) in 11.5 % of sim games, none of
   Java's): T-880 turned that start's facing from 3 to 4, so the sim's round-1 skid-offs fall below 3 %.
6. **MOVED / BRANCH:** 8-16 groups against the 2026-12-06 table, nearly every one carried by the Java move (old
   fork -> 6463b6e96d -> auto-wake off), a few by the sim's new dice, Hunchback Downtown by T-880.

## The reference and the gate (what was run)

- `parity_sources.json`: the 10 set entries point at `javaref-6463b6e96d-nowake/...` with `auto_wake_pilot` false;
  `javaref-6463b6e96d` moved to `excluded`. `reference build`: 61 cells, 33 groups, 13,200 Java games, same seeds and
  sim counts as before (27,200 sim games), reference sha `a92ccfefd27f96d4`.
- Gate (`gate --workers 6 --verbose`, tree `5ec31b9`, compiled pathfinder): 468 s. The same sim records read against
  the 2026-12-16 (auto-wake on) reference (`--sim-records`), for the before / after split. Output, sim records and
  the scripts (`check_data.py`, `java_move.py`, `summarize.py`, `moved_split.py`, `panel_z.py`, `big_sample.py`) in
  `runs/outcome_parity/gate-nowake/`.
- Large sim samples (the committed rule): 8 groups with a quantity at |z| >= 2 or a flagged cell, 5,000 games per start
  pair, seeds 100,000-104,999, 80,000 games, 39 min at 6 workers (`big5000-run2/`; a first try from the wrong
  working directory, `big5000/`, failed on every Downtown / BattleForce 2 board load and is not read).

## Results

**No group is flagged.** Verdicts against the 2026-12-06 table: 21 ok, 12 MOVED, 0 BRANCH. Four single cells carry a
`*` (dual Trebuchet Downtown (13,0) WIN -11.2, Princess UrbanMech Downtown (8,1) WIN +9.8, Princess Locust BF2 (0,0)
DRAW +4.0, Princess Jenner Downtown (8,1) CAP +3.5): 4 of 244 cell quantities at the per-test 1 %, about 2.4 by chance.

Every group, sim - Java in points (SE); start pairs pooled with equal weights:

| group | WIN | LOSS | DRAW | verdict |
|---|---|---|---|---|
| dual Hunchback BF2 | -3.0 (3.1) | +3.9 (3.0) | -0.9 (1.8) | ok |
| dual Hunchback Downtown | +0.6 (2.8) | +2.8 (2.9) | -3.4 (2.8) | ok |
| dual Jenner BF2 | -1.8 (3.1) | +1.5 (3.1) | +0.2 (1.4) | MOVED |
| dual Jenner Downtown | -0.6 (3.0) | +1.8 (3.1) | -1.1 (1.8) | ok |
| dual Locust BF2 | +5.2 (3.0) | -6.8 (3.0) | +1.5 (2.0) | ok (watch) |
| dual Locust Downtown | -1.9 (2.8) | +0.3 (2.8) | +1.6 (2.2) | ok |
| dual Preta BF2 | -3.8 (3.0) | +4.6 (3.0) | -0.9 (1.2) | ok |
| dual Preta Downtown | -2.0 (2.9) | -0.4 (3.2) | +2.4 (2.6) | MOVED |
| dual Trebuchet BF2 | +4.1 (3.0) | -2.4 (3.1) | -1.8 (1.5) | ok |
| dual Trebuchet Downtown | -5.9 (2.9) | +7.0 (3.0) | -1.1 (2.7) | MOVED (watch) |
| dual UrbanMech BF2 | -1.5 (2.9) | +4.2 (2.9) | -2.8 (2.9) | ok |
| dual UrbanMech Downtown | -0.6 (2.8) | +0.2 (2.8) | +0.4 (2.9) | ok |
| dual UrbanMech Woodland | +2.0 (2.7) | +4.5 (2.7) | -6.5 (3.1) | MOVED (watch) |
| Princess Hunchback BF2 | +2.1 (2.9) | -2.4 (3.0) | +0.2 (1.3) | MOVED |
| Princess Hunchback Downtown | -3.0 (2.7) | +3.6 (3.0) | -0.6 (2.2) | ok |
| Princess Hunchback Woodland | +6.6 (2.8) | -7.2 (2.9) | +0.6 (1.3) | ok (watch) |
| Princess Jenner BF2 | +3.0 (2.7) | -3.0 (2.8) | +0.0 | MOVED |
| Princess Jenner BF2 park3-13 | -0.4 (2.9) | +0.4 (2.6) | +0.0 | ok |
| Princess Jenner Downtown | -0.2 (2.5) | -1.2 (2.6) | +1.5 (1.2) | ok (watch: CAP) |
| Princess Jenner Woodland | -0.1 (2.6) | +0.1 (2.4) | +0.0 | ok |
| Princess Jenner Woodland park6-5 | +1.6 (2.7) | +0.5 (2.5) | -2.1 (1.3) | MOVED |
| Princess Locust BF2 | -3.2 (2.4) | +0.5 (2.5) | +2.8 (1.0) | ok (watch: DRAW) |
| Princess Locust Downtown | +4.4 (1.9) | -2.6 (2.6) | -1.8 (2.1) | ok (watch) |
| Princess Locust Woodland | -3.0 (2.1) | +2.6 (2.2) | +0.4 (0.8) | ok |
| Princess Preta BF2 | -1.0 (2.8) | -0.6 (2.8) | +1.6 (0.9) | ok |
| Princess Preta Downtown | -1.6 (1.8) | +2.9 (2.9) | -1.2 (2.8) | MOVED |
| Princess Preta Woodland | -1.6 (2.5) | +0.8 (2.6) | +0.9 (0.7) | ok |
| Princess Trebuchet BF2 | -0.1 (3.0) | +2.6 (3.0) | -2.5 (1.3) | MOVED |
| Princess Trebuchet Downtown | -2.9 (2.5) | +3.0 (3.0) | -0.1 (2.4) | MOVED |
| Princess Trebuchet Woodland | -2.5 (2.9) | +1.8 (2.9) | +0.8 (1.1) | MOVED |
| Princess UrbanMech BF2 | -2.2 (2.5) | +3.1 (2.9) | -0.9 (2.1) | MOVED |
| Princess UrbanMech Downtown | +0.4 (2.7) | -0.2 (3.1) | -0.1 (2.4) | ok (watch: a cell) |
| Princess UrbanMech Woodland | -1.5 (2.5) | -1.0 (2.9) | +2.5 (2.3) | ok |

(CAP follows DRAW in every group; per-cell rows and CAP in `gate-newref.log`.)

**Distribution against chance** (group quantities WIN / LOSS / DRAW, 99; cells, 183):

| reading | flagged groups | groups at abs(z) >= 2 (chance 4.6 %) | sum z^2, groups (df 99, sd 14) | cells at abs(z) >= 2 | sum z^2, cells (df 183, sd 19) |
|---|---|---|---|---|---|
| 2026-12-16: sim `f22eca2`, Java auto-wake on | 2 | 8 (8.1 %) | 115.5 | 13 (7.1 %) | 211.3 |
| sim on master, Java auto-wake on | 1 (dual Locust BF2) | 4 (4.0 %) | 95.7 | 8 (4.4 %) | 172.1 |
| **sim on master, Java auto-wake off** | **0** | 8 (8.1 %) | 110.9 | 10 (5.5 %) | 202.5 |

Mean |gap| (largest) per arm, against what chance alone gives with these SEs (the mean of sqrt(2/pi) SE):

| arm | WIN | LOSS | DRAW | chance alone W / L / D |
|---|---|---|---|---|
| Princess, 2026-12-16 | 2.2 (+6.4 Hunchback BF2) | 2.8 (-8.0 Trebuchet Downtown) | 1.1 (-3.1) | |
| Princess, now | 2.1 (+6.6 Hunchback Woodland) | 2.0 (-7.2 Hunchback Woodland) | 1.0 (+2.8 Locust BF2) | 2.1 / 2.2 / 1.3 |
| dual, 2026-12-16 | 2.3 (-7.2 Jenner Downtown) | 2.6 (-8.2 UrbanMech BF2) | 2.0 (+5.0) | |
| dual, now | 2.5 (-5.9 Trebuchet Downtown) | 3.1 (+7.0 Trebuchet Downtown) | 1.9 (-6.5 UrbanMech Woodland) | 2.3 / 2.4 / 1.8 |

By board, now (mean |gap| W / L / D): Princess BF2 2.0 / 2.0 / 1.3, Downtown 2.1 / 2.3 / 0.9, Woodland 2.6 / 2.2 / 0.9,
park cells under 2.1; dual BF2 3.2 / 3.9 / 1.3, Downtown 1.9 / 2.1 / 1.7, Woodland (one group) 2.0 / 4.5 / 6.5.
The Princess arm sits at chance on every quantity; the dual arm's LOSS is 0.7 points above it.

**The watch groups at 5,000 sim games a start pair** (the committed rule; the gap's SE is now Java's alone):

| group | gate (800 sim) | 5,000 a pair | verdict |
|---|---|---|---|
| dual Locust BF2 | WIN +5.2, LOSS -6.8 (z -2.2) | WIN +6.3 (z +2.5), LOSS -5.6 (z -2.2) | unresolved |
| dual Trebuchet Downtown | WIN -5.9 (z -2.0), LOSS +7.0 (z +2.4) | WIN -4.4 (z -1.8), LOSS +5.4 (z +2.2) | unresolved |
| dual UrbanMech Woodland | DRAW -6.5 (z -2.1), LOSS +4.5 | DRAW -6.3 (z -2.4), CAP -6.6 (z -2.5), LOSS +5.2 (z +2.3) | unresolved |
| Princess Hunchback Woodland | WIN +6.6 (z +2.4), LOSS -7.2 (z -2.5) | WIN +4.4 (z +1.9), LOSS -4.4 (z -1.8) | noise |
| Princess Jenner Downtown | CAP +2.1 (z +2.2), cell (8,1) CAP +3.5 * | CAP +1.2 (z +1.7), cell CAP +2.2 | noise |
| Princess Locust BF2 | DRAW +2.8 (z +2.8), cell (0,0) +4.0 * | DRAW +1.8 (z +2.6) | noise by size (under 3 points) |
| Princess Locust Downtown | WIN +4.4 (z +2.4) | WIN +1.8 (z +1.2) | noise |
| Princess UrbanMech Downtown | cell (8,1) WIN +9.8 * | group 0.2; cells (8,1) +8.2 (z +3.0), (13,0) -8.7 (z -2.6) | noise at the group; the two cells opposite and Java-limited |

None is real by the rule; none reaches the family-wise 3.5. The three unresolved ones are all dual arm, 5-6 points at
z 2.2-2.5, each bounded by Java's 200-400 games (95 % interval about +-6 points around the gap). What each looks like:

- *Dual Trebuchet Downtown*, all in (13,0) (WIN -10.4, z -2.9 at 5,000): the RL unit's round-1 skid-off from (13,0)
  13.5 % sim against 8.0 % (16 of 200) in Java's dual arm, but 14.0 % (28 of 200) in Java's Princess arm from the same
  start and first-move policy: Java's 8.0 is most likely its own sample (pooled Java 11.0 % of 400, sim 13.5, z 1.6);
  that is about +5 LOSS points of the cell. The rest is the opponent dying less (WIN by "destroyed otherwise" 17.8 vs
  23.5 %) with the opponent falling less: 0.69 vs 1.03 falls a game (z -4.9), T-802's shape. Plausible cause:
  T-802 (about 3-6 WIN points in the cell) plus Java's skid sample. Cheapest test: T-802's own next step (per-unit
  PSR failures from Java's roll log against the sim's round log in a dual cell), then 400 more Java games of this
  cell (about 40 min at 2 lanes).
- *Dual UrbanMech Woodland*: the sim caps less (42.2 vs 48.8 %) and its RL unit loses more by centre torso (16.0 vs
  11.2 %); rounds 25.2 / 26.3, pilot hits, falls, prone rounds alike. Java's own DRAW moved +6.8 with auto-wake off
  (400 vs 400 games, z about 1.9), so some of the gap may be Java's sample. No mechanism found. Cheapest test: 400 more
  Java games (seeds 400-799, about 30 min at 2 lanes).
- *Dual Locust BF2*: the sim's RL wins more (WIN +6.3), most in (0,0) (LOSS -9.7, z -2.7); every ending class a little,
  RL pilot hits 2+ 24.7 vs 30.0 %, falls alike. Opposite to T-802's direction (a scripted opponent that falls less
  would make the sim's RL win less). No mechanism found. Cheapest test: 400 more Java games (2 x 200).

**MOVED, each move split into Java and sim parts** (`moved_split.py`; "Java" = the change of the Java share, old fork
2026-12-06 -> 6463b6e96d auto-wake on -> off; "sim" = accepted -> `f22eca2` -> now):

| group | quantity: gap accepted -> now | Java share | sim share | proposed cause |
|---|---|---|---|---|
| dual Jenner BF2 | WIN +5.0 -> -1.8; LOSS -6.7 -> +1.5 | WIN 40.7 -> 49.2 -> 48.8 | 45.7 -> 51.2 -> 47.0 | reference: the merged Java's fire control (T-212 / T-340 ported in both) |
| dual Preta Downtown | WIN +7.0 -> -2.0; DRAW / CAP +5.4 / +5.3 | WIN 22.0 -> 32.2 -> 34.0 | 29.0 -> 30.4 -> 32.0 | reference: merged Java |
| dual Trebuchet Downtown | WIN +2.2 -> -5.9 | WIN 32.0 -> 31.8 -> 38.0 | 34.2 -> 31.8 -> 32.1 | reference: auto-wake off; residue unresolved (above) |
| dual UrbanMech Woodland | DRAW -1.5 -> -6.5; CAP -0.9 -> -6.6 | DRAW 46.5 -> 42.2 -> 49.0 | 45.0 -> 41.0 -> 42.5 | reference (auto-wake off, +6.8) and sim (-2.5); unresolved (above) |
| Princess Hunchback BF2 | WIN -3.0 -> +2.1 | WIN 44.3 -> 33.5 -> 34.0 | 41.3 -> 39.9 -> 36.1 | reference: merged Java (-10.8), sim -5.2 (Princess ports, T-880) |
| Princess Jenner BF2 | WIN -2.5 -> +3.0; LOSS +3.0 -> -3.0 | WIN 28.7 -> 31.2 -> 26.2 | 26.2 -> 28.8 -> 29.2 | both: auto-wake off (-5.0) and sim +3.1; z 1.1 |
| Princess Jenner Woodland park6-5 | WIN -4.0 -> +1.6 | WIN 75.5 -> 77.8 -> 74.8 | 71.5 -> 77.2 -> 76.4 | sim: the Princess ports of 2026-12-16 (+5.7 by `f22eca2`) |
| Princess Preta Downtown | LOSS -3.2 -> +2.9 | LOSS 62.0 -> 49.5 -> 48.0 | 58.8 -> 48.1 -> 50.9 | reference (-14.0) and sim (-7.9): merged Java and its Princess ports |
| Princess Trebuchet BF2 | LOSS -3.2 -> +2.6 | LOSS 53.3 -> 56.0 -> 52.8 | 50.2 -> 54.6 -> 55.4 | sim: Princess ports of 2026-12-16 (+4.4 by `f22eca2`) |
| Princess Trebuchet Downtown | WIN +4.2 -> -2.9; LOSS -5.7 -> +3.0 | LOSS 65.0 -> 57.8 -> 51.5 | 59.3 -> 49.8 -> 54.5 | reference (merged Java -7.2, auto-wake off -6.3) and sim |
| Princess Trebuchet Woodland | WIN +4.2 -> -2.5; LOSS -4.2 -> +1.8 | WIN 38.5 -> 33.0 -> 33.8 | 42.6 -> 37.5 -> 31.2 | sim (-11.4: Princess ports, then -6.3 since `f22eca2` on new dice, z about 2.6 as two 800-game samples) and reference (-4.7) |
| Princess UrbanMech BF2 | LOSS -3.2 -> +3.1 | LOSS 63.0 -> 68.0 -> 63.2 | 59.8 -> 62.6 -> 66.4 | sim (+6.5: Princess ports, T-880 dice) |

Every MOVED group is unflagged against the new Java, so by the committed rule each is the reference change, the sim
rules since 2026-12-06, or both, as listed. Two BRANCH groups of the 2026-12-16 reading (Princess Trebuchet Downtown,
dual UrbanMech BF2) are no longer flagged: auto-wake, as the [auto-wake entry](2026-12-17-auto-wake-off-parity.md)
showed on 800 games.

**Panel rows** (13 flags in the gate; every scalar's z over all 61 cells read with `panel_z.py`):

- *Opponent falls, dual arm*: 8 flags, sim fewer; over the 27 dual cells mean z -2.5, 19 at |z| >= 2 (Princess arm
  +0.1). Systematic: T-802 as recorded, unchanged by auto-wake off.
- *Fire range (mean)*: 2 flags (12 on 2026-12-16), sim shorter; over the Princess cells mean z -1.6, 13 of 34 at
  |z| >= 2. **A measurement difference, not a rule**: the sim's record counts the range of the game's last round
  (`outcome_parity.py:531`, the post-movement snapshot of every round), Java's never does (the range is read from the
  firing report of the RL unit's *next* decision, `outcome_parity.py:716`; the last round has none): 12,758 of 16,400
  sim Princess games carry a last-round range, 0 of 8,000 Java games. Dropping the last round on both sides: mean z
  +0.06, none at |z| >= 2, sum z^2 20.9 on 34 cells (137.0 as recorded); dual 42.2 -> 22.3 on 27. New T-886.
- Isolated: rl engine hits (dual Trebuchet BF2 (8,1), z +3.3), opp heat mean (dual Trebuchet BF2 (0,0), -3.3), opp
  gyro hits (dual Locust Downtown (8,1), +3.4): 3 against about 1.4 by chance once the two systematic rows are set
  apart, none in a cell the large sample covers. Consistent with chance.
- In the 5,000-game samples, rows on rare events where Java has none in 200 games (rl / opp hot rounds 14+,
  shutdown rounds: Locust BF2 / Downtown, UrbanMech Downtown) flag at z 4-7.5: Java's SD is 0 there, so the Welch z
  uses the sim's alone. Over all cells the share of unit-games with a 14+ heat round agrees per unit (Locust sim 1.39 /
  Java 1.73 %, UrbanMech 1.60 / 1.48, Jenner 3.86 / 4.71, Hunchback 1.31 / 1.20, Trebuchet 0.28 / 0.25, Preta 0 / 0).
  Not evidence.
- Gone since 2026-12-16: T-820's RL prone rounds at Trebuchet Downtown (13,0) read 3.02 sim / 2.91 Java (z +0.2; 5.39
  on 2026-12-16's sim), and the dual arm's excess rounds and prone rounds (mean z +1.1 / +0.9 against the auto-wake-on
  Java, +0.1 / +0.1 now): both were auto-wake.

**T-803** (Hunchback round-1 skid-offs from Downtown (13,0)): 0 of 400 sim games in both arms (11.5 / 13.2 % on
2026-12-16), Java 0 of 200 each. T-880 changed that start's facing (3 -> 4, toward the centre), the likeliest cause
(not isolated here). Other units from (13,0), sim / Java: Trebuchet 11.2 / 14.0 (Princess) and 14.0 / 8.0 (dual), Jenner
13.2 / 13.0 and 13.5 / 13.5, Preta 18.8 / 22.0 and 21.5 / 19.0, UrbanMech 0 / 0.

**Against the predictions.** (1) Predicted 0-3 flags, most likely dual Trebuchet Downtown LOSS and dual UrbanMech
Woodland DRAW: 0 flags; those two are the nearest (z 2.4 and -2.1 in the gate), with dual Locust BF2 and Princess
Hunchback Woodland; Princess Downtown and the two closed groups stay unflagged, right. (2) At most one real: none, and
the unresolved three are dual arm, right in direction. (3) 6-10 % of group quantities at |z| >= 2: 8.1 %; LOSS z^2
30-50: 38.2; Princess mean |gap| 2.0-2.1 (predicted 2.5-3.5: better). (4) Fire range: predicted about 10 flags, found 2,
and found the cause (a measurement); opp falls about 5: 8; T-820 predicted to stay flagged: gone. (5) T-803 below 3 %:
0 %. (6) 8-16 MOVED / BRANCH, mostly the Java move: 12, about half carried by the Java move, half by the sim's
(the Princess ports already in `f22eca2`, and the new dice).

## Conclusion

Against megamek 6463b6e96d with auto-wake off, the sim on master plays the gate's 33 groups within the gate's
thresholds: no group is flagged, the two flags of 2026-12-16 were auto-wake, and the spread of the gaps is what
chance gives at these sample sizes (sum of z^2 110.9 on 99, Princess mean |gap| at its chance value on every
quantity). The 8 groups that came near the line were replayed on 5,000 sim games a start pair: 5 are the sim's sample,
3 dual-arm groups stay 5-6 points apart at z 2.2-2.5, inside what one gate run gives by chance and limited by Java's
200-400 games; one of them (dual Trebuchet Downtown) has a plausible part-cause in T-802. What is still different is
small and named: the dual arm's scripted opponent falls less (T-802; not the training opponent), the ending labels
(T-804), and a measurement artefact in the fire-range row (T-886).

**For training: nothing left is large enough to matter.** Training plays the Princess arm; there every group is within
chance (largest |gap| at 5,000 games: 4.4 points, z 1.9, Hunchback Woodland), and a 3-4-point outcome difference
in one matchup would not change what a policy learns. The open dual-arm residues concern the scripted second RL
client of the validation harness, not Princess. On this evidence the sim is ready for the retrain once the table is
recorded.

## Proposed record (after review, on the integrated tree)

`outcome_parity.py gate --workers 6 --record --causes <file>` with the causes file `{}`: no group is flagged, so every
group records status A and no cause is stored (`record_accepted` keeps causes for B groups only). The MOVED causes
above go in the record commit's message. `test_parity_gate.py::TestCheckedIn::test_accepted_table_covers_the_reference_and_names_every_known_gap`
fails until then (the table names reference `f30aabc4a63d847a`; this one is `a92ccfefd27f96d4`).

## Next steps

1. Review, then `--record` on the integrated tree (T-581); merge this branch with `recollect-parity` and
   `t361-auto-wake-off` (both contained in it).
2. T-886: drop the last round from the sim's fire range (or read Java's last firing report from the terminal
   observation), rebuild nothing (the Java records carry the per-round trace); S.
3. T-887: decide the three unresolved dual groups with 400 more Java games each (dual UrbanMech Woodland seeds 400-799;
   dual Locust BF2 and dual Trebuchet Downtown 2 x 200), about 1.5 h at 2 lanes, after T-802's roll-log comparison.
4. T-802, T-804 as recorded; T-821 (stored sets with auto-wake on) is independent of the gate.
