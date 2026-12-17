# T-581 / T-800: the parity gate on the auto-wake-off reference, sim on master

> **Bottom line** — *Parity gate on the auto-wake-off Java reference* · kind `validation` · verdict `in-progress`
> **Q:** Does the sim on master play the same games as megamek 6463b6e96d over the whole-game gate, every Java cell re-collected with auto-wake off?
> **A:** Running.

Date: 2026-12-17 · Status: in-progress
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

- `docs/TODO.md`, block 1: T-208 from the branch (parity re-collected) with master's "passive starts" kept in
  its *Next*; T-581 and T-800 from the branch; T-070, T-790, T-073 from master (rewritten there); T-012 and T-741 dropped
  (closed on master). Block 2: the branch's T-820, T-821, T-802, T-803, T-804 and master's T-881 to T-885; T-361
  dropped (closed on the branch).
- `docs/sim-status.md`: master's Jump and Sprint rows (T-764, T-765), the branch's Prone row (auto-wake off).
- `docs/experiments/README.md`: master's, regenerated (`experiment_index.py build`).
- Code merged without conflict; the branch's sim change is a docstring (`game_movement.py`). Compiled pathfinder:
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

## Results

Running.
