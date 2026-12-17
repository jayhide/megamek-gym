# Re-collection P6: passive opponent starts on the merged sim and the merged Java

> **Bottom line** — *P6 re-collection: passive opponent starts, merged sim and Java* · kind `validation` · verdict `measured`
> **Q:** From which Downtown starts is Java's merged Princess shown to park (two thirds of >= 3 games without contact), the user's new rule?
> **A:** 57 start / strip pairs, 21 on the south strip that default configs use (Hunchback 6, Trebuchet 5, UrbanMech 7, Preta 3; was 12). 435 Java games; the sim picks which starts are asked.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `recollect-p6`: sim cells on `8a9ced1` (master `9b011a9` merged), data file and tests on the branch head (master `7476de8` merged as `0591e75` with the review's fixes); megamek `6463b6e96d` (main, the merged upstream)

## Question

T-400 / T-208 package P6. `megamek_gym/sim/passive_opponent_starts.json` (the opponent start hexes left
out of training deployment by default, `exclude_passive_opponent_starts`) was measured on sim `0fea999`
(old fork rules, the seeded tie draw) with the Java parking hexes from megamek `d395ccd52c` and
`rl-mtc-dump 4496dba65f`. Re-measure it with the merged sim (defensive posture, hold credit, the new
long-range targets, building steps, roof rules, Java's tie order) by the documented rule and tool, check
the sim-passive starts against the merged Java, write the new file and make `tests/test_passive_starts.py`
compare the merged sim with no old-rule switch.

## Design

- **Sim**: `tools/analysis/princess_start_hexes.py measure -k 100 --max-rounds 40` on the 28 cells of the
  current file (5 boards x 6 units, Grasslands without Jenner / Locust, as before), from a clean worktree at
  this branch's first commit. `--reps 1`: since the tie-break port (T-335) nothing is rolled before contact
  and a further rep repeats the same games (the tool's docstring), so the old 10 / 20 tie streams on
  Downtown collapse to one: 99 games per hex instead of 990 / 1,980.
- **Rule**: unchanged (share >= 0.5, 0.3 margin, half the no-contact games parked on the board's Java
  parking hexes; or a listed Java-confirmed parking start without the margin). Outside Downtown no board
  has a Java parking hex, so nothing there can be cut by construction; the measurement is still stored.
- **Java**: every start with a sim no-contact share >= 0.5 on Downtown (the only board where the rule can
  cut), plus two controls (a start the sim does not park from), against the RL unit standing still on
  three hexes of the opposite strip (its west end, middle and east end, `spread(other, 3)`), one game each,
  40 rounds, real Princess, firing on, forced withdrawal off. Contact = line of sight between the two
  positions after any movement phase (the sim's LOS table, as the tool) or damage to either unit. Seeded
  real-Princess games are not reproducible run to run (identity-hash ties), so a start counts as parking
  in Java when at least two of its three games have no contact and end on a cul-de-sac / listed parking
  hex. A sim-cut hex that Java does not park from stays in the zone (the rule needs both).

### Design change (2026-12-16, before the Downtown extension, the fix-p4 comparison and every Java game)

The single-rep measurement (cells `runs/princess_starts_p6_716c0d3/`, sim `716c0d3`) was run as designed and its
Downtown summary seen. It shows that **dice are rolled before contact on Downtown**: in 940 of 6,174 Downtown
games a unit falls before the first line of sight or in a game without one (pass-through recorders on the fall
pilot-damage roll, below), the first traced one a Hunchback Princess skidding on pavement in round 7
(`game_movement._skid`, a failed skid check). The tool's docstring ("nothing is rolled before contact") and the
design's reason for `--reps 1` are wrong for Downtown: a no-contact game there depends on its dice stream. So
Downtown goes back to the former tie-stream counts, now dice streams: `--reps` 10 for the Hunchback, Jenner and
Trebuchet, 20 for the Locust, Preta and UrbanMech (streams 1 .. 9 / 19 measured with `--rep0 1` on the same
commit and added with the tool's `merge`). The file is built from the merged cells; the other boards keep one
stream (no Java parking hex there, nothing can be cut). The rule, threshold and margin are unchanged.

### Design change 2 (2026-12-16, after merging master `9b011a9` + docs into this branch as `f5c6b15`; before any new sim cell or Java game)

The user's decision (`docs/DECISIONS.md`, 2026-12-16): leave out every Downtown start from which Java's
Princess is shown to park, without the 0.3 margin. Committed here before the re-measure; the old rule
(threshold, margin, `JAVA_PARKING` / `JAVA_PARKING_STARTS`) no longer decides anything.

- **Parked Java game**: Princess (megamek `6463b6e96d`, real Princess, firing on, forced withdrawal off) from the
  start against the RL unit standing still on a hex of the strip opposite the start's strip, and the game
  **runs to the 40-round cap without contact**: no line of sight between the two units at any recorded decision
  (the sim's LOS table, as before) and no damage to either. The director's wording added "and ends in one of
  her known parking spots"; that clause is dropped: a 40-round game with no contact against a unit that never
  moves is a game she never comes to (the key's meaning), and the clause would need a hand-kept hex list. The
  end hex of every game is in its Java record (under `runs/` only, not in the data file), and the entry reports which cut starts end elsewhere than the three
  named groups (cul-de-sac (9,12) / (10,12) / (10,13), (1,15), the north-west bowl (4,3) / (4,4) / (5,3)).
  A game that ends early (a unit destroyed, e.g. by falls) is not parked.
- **Rule**: a (unit, strip, start) of Downtown is cut when it has at least 3 Java games and at least
  **two thirds** of them parked (`3 * parked >= 2 * games`). A game counts for every strip whose opposite strip
  holds its stationary hex (a corner start is on two strips). Every Downtown strip, not only south (north
  matters with `swap_start_sides`, west / east with `deploy_axis: ew`). The sim measurement selects which
  starts Java is asked about and is stored next to the Java counts; it does not decide.
- **Which starts get Java games, and how many**: (a) every (unit, strip, start) already in `runs/p6_java`,
  filled to 3 games (the corners with one shared game: the two other hexes of `spread(opposite, 3)`, seed 1);
  (b) every Downtown (unit, strip, start) whose new sim no-contact share is >= 0.5 and that has no Java game,
  3 games (`spread(opposite, 3)`, seed 1); (c) every start whose first 3 games are split (1 or 2 parked of
  3) gets 3 more on the same three hexes (seed 2: Java's Princess is not reproducible run to run, so a
  repeat is a new sample) and is judged on 6 (cut at 4 or more). At 3 of 6 the split is reported with the
  counts and the start stays in the zone. From the existing records (already seen) (c) is today: Hunchback
  south (9,15) (10,15) (11,16) (12,15) (12,16) (13,16) (3,16) (9,16), north (6,0), west (0,13) (1,2) (0,3),
  east (14,13) (15,13) (15,16); Preta north (4,1) (6,0), south (12,15) (4,15) (8,16) (11,16) (12,16)
  (13,16), east (14,12) (14,4) (15,16); Trebuchet north (4,1) (6,0), south (10,15) (12,15) (12,16) (6,16)
  (7,15), west (1,1); UrbanMech north (1,1) (3,1) (4,1) (1,0) (5,0), south (9,15) (10,15) (11,16) (12,15)
  (12,16) (13,16) (9,16), west (1,0) (1,2), east (15,6) (15,7) (15,8) (15,9) (15,16); Locust north (15,0);
  plus whatever (a) and (b) leave split.
- **Sim** (stored, selects (b)): from a clean detached worktree at the commit of this design, compiled pathfinder
  built there: Downtown 10 dice streams for Hunchback / Jenner / Trebuchet, 20 for Locust / Preta / UrbanMech;
  BattleForce 2, Woodland and Desert Mountain 2 one stream (Woodland / Desert re-measured, not carried over,
  to show they did not move); Grasslands: the Preta cell re-measured and compared game by game with
  `716c0d3`, the other three carried over only if it is identical. The file records each cell's commit.
- Not cut off Downtown (the decision is Downtown's); sim-passive starts elsewhere are listed in the entry.

## Prediction 2 (before any new measurement)

1. South strip: the ~20 starts of the director's count stay cut (Hunchback 6, Trebuchet 5, UrbanMech the
   six cul-de-sac starts and (0,16), Preta (10,15) (12,15)); the repeats of the 2-of-3 starts end at 4 or more
   of 6 (the unparked game is the one against the north strip's east end, which sees her in round 3 in Java
   and the sim alike). Preta (12,15) is the least certain. Nothing new on the south strip from (b).
2. North / west / east: the north-west group (parking in (4,3) / (4,4) / (5,3)) is cut for the Hunchback,
   Preta, Trebuchet and UrbanMech, and the east-edge UrbanMech starts (15,6) .. (15,9) and Hunchback (15,14);
   these only change `swap_start_sides` / `deploy_axis: ew` configs.
3. Sim: the Downtown no-contact shares move by less than 0.05 on most hexes from `716c0d3`; Woodland, Desert
   and the Grasslands Preta reproduce `716c0d3` exactly.

## Prediction (written before any measurement; three trial games seen: Hunchback (12,15) and (0,16) and UrbanMech (12,15) never in sight)

1. The cut stays Downtown south only: Hunchback 6 and Trebuchet 5 (each list within one hex of the old
   one), UrbanMech (0,16); Preta, Jenner, Locust none; nothing on any other strip or board. Total 12 +- 2.
2. Hold credit and the defensive posture make the sim's Princess more static: the no-contact shares of the
   south strips rise, so where a list changes it shrinks (the margin rule failing) rather than grows.
3. Java's merged Princess still parks in the (9,12) / (10,12) / (10,13) cul-de-sac from the Hunchback's and
   Trebuchet's cut starts, and on (1,15) from the UrbanMech's (0,16): no sim-cut hex dropped for lack of
   Java parking.

Rejected if any of 1-3 fails; the file is written from the measurement either way.

## Results (design change 2: sim `8a9ced1`, megamek `6463b6e96d`)

Records (gitignored): sim cells `runs/princess_starts_p6_8a9ced1/` (from a clean detached worktree at `8a9ced1`,
compiled pathfinder built there, fingerprint `d7c9b24c4bdd4180`); Java games `runs/p6_java/` (256, carried over: the
same megamek build, played before this design) and `runs/p6_java2/` (179 new: 161 split repeats, 12 corner fills, 6
asked by the new sim measurement); scripts and the evidence tables `runs/analysis/p6/scripts2/`,
`runs/analysis/p6/java_evidence_final.json`. The data file is built by the tool (the 256 records of `runs/p6_java` predate the records' `megamek_commit`
field; `build` refuses them without `--java-commit` since the review):
`poetry run python tools/analysis/princess_start_hexes.py build runs/princess_starts_p6_8a9ced1 --java runs/p6_java runs/p6_java2 --java-commit 6463b6e96dff1f3ef027066226625e1ddeaa9cea --write`.

### The list (measured)

Every Downtown start / strip Java was asked about, with Java parked / games and the sim's no-contact share (the
tool's `measured` / `java` in the data file). Jenner: no start has a sim share >= 1/2 (highest 0.16), none asked.
Cut = at least 3 games, two thirds parked. **South** is the strip the opponent starts on in default configs
(`swap_start_sides` adds north, `deploy_axis: ew` uses west / east).

| Unit | Strip | Cut: hex (Java parked / games, sim share) | Asked, kept |
|---|---|---|---|
| Hunchback | south | (9,15) 4/6, 0.79; (10,15) 4/6, 0.86; (11,16) 4/6, 0.79; (12,15) 4/6, 0.78; (12,16) 4/6, 0.82; (13,16) 4/6, 0.79 | (3,16) 2/6, 0.36; (9,16) 2/6, 0.52; (15,16) 3/5, 0.29 |
| Hunchback | north | (1,0) 3/3, 1.00; (1,1) 3/3, 1.00; (3,1) 3/3, 1.00; (4,1) 3/3, 1.00; (5,0) 3/3, 0.95 | (6,0) 3/6, 0.52 |
| Hunchback | west | (0,2) 3/3, 0.92; (0,13) 4/6, 0.58; (1,0) 3/3, 0.98; (1,1) 3/3, 0.99 | (0,3) 3/6, 0.63; (1,2) 3/6, 0.73 |
| Hunchback | east | (14,13) 4/6, 0.61; (15,13) 4/6, 0.67; (15,14) 3/3, 0.62; (15,16) 5/7, 0.51 | — |
| Trebuchet | south | (10,15) 4/6, 0.93; (11,16) 3/3, 0.79; (12,15) 4/6, 0.71; (12,16) 4/6, 0.88; (13,16) 3/3, 0.79 | (3,16) 0/3, 0.37; (6,15) 0/3, 0.51; (6,16) 1/6, 0.48; (7,15) 1/6, 0.38; (9,15) 0/3, 0.48 |
| Trebuchet | north | (1,0) 3/3, 0.98; (1,1) 4/4, 0.98; (3,1) 3/3, 1.00; (4,1) 4/6, 0.92 | (6,0) 3/6, 0.45 |
| Trebuchet | west | (1,0) 3/3, 1.00 | (0,2) 0/3, 0.61; (1,1) 2/6, 0.87 |
| Preta | south | (8,16) 4/6, 0.72; (10,15) 3/3, 0.92; (12,15) 4/6, 0.63 | (4,15) 2/6, 0.41; (4,16) 0/3, 0.51; (9,15) 0/3, 0.52; (11,16) 2/6, 0.68; (12,16) 3/6, 0.64; (13,16) 2/6, 0.68; (15,16) 1/5, 0.12 |
| Preta | north | (1,0) 3/3, 0.91; (1,1) 3/3, 0.91; (3,1) 3/3, 0.92; (4,1) 4/6, 0.89 | (6,0) 3/6, 0.57 |
| Preta | west | (1,0) 3/3, 0.99; (1,1) 3/3, 0.88 | (0,2) 0/3, 0.51 |
| Preta | east | — | (14,4) 1/6, 0.45; (14,12) 2/6, 0.42; (15,16) 1/7, 0.39 |
| UrbanMech | south | (0,16) 3/3, 0.84; (9,15) 4/6, 0.82; (10,15) 4/6, 0.90; (11,16) 4/6, 0.87; (12,15) 4/6, 0.89; (12,16) 4/6, 0.83; (13,16) 4/6, 0.86 | (9,16) 2/6, 0.53; (15,16) 3/5, 0.39 |
| UrbanMech | north | (1,1) 4/6, 0.97; (3,1) 4/6, 0.97; (4,1) 4/6, 0.99 | (1,0) 2/6, 0.42; (5,0) 2/6, 0.93 |
| UrbanMech | west | (0,16) 3/4, 0.43; (1,0) 4/6, 0.55; (1,1) 4/4, 0.95; (1,2) 4/6, 0.54 | — |
| UrbanMech | east | (15,6) 5/6, 0.58; (15,7) 4/6, 0.64; (15,8) 4/6, 0.51; (15,9) 4/6, 0.50; (15,16) 5/7, 0.63 | (15,5) 0/3, 0.53 |
| Locust | south | — | (10,15) 0/3, 0.53; (11,16) 0/3, 0.53; (12,16) 0/3, 0.42 |
| Locust | north | — | (6,0) 0/3, 0.48; (12,0) 0/3, 0.41; (15,0) 1/6, 0.43 |

South, 21 (was 12: Hunchback 6, Trebuchet 5, UrbanMech (0,16)): the Hunchback's and Trebuchet's lists are unchanged;
the UrbanMech gains its six cul-de-sac starts (the 0.3 margin had kept them), the Preta (8,16), (10,15), (12,15).
North 16, west 11, east 9 (none before). Every parked game from a cut Hunchback or UrbanMech south start ends in
the cul-de-sac (or on (1,15) from (0,16)), the Trebuchet's in it but for one each from (11,16) and (13,16) (on (13,11));
of the unparked games from the cut south starts 28 of 34 are the ones against the north strip's east end (15,1)
(contact in round 2 .. 9), the rest against (8,0) or (1,0).

**Which new Java games changed the list** (against reading the first three games with the same two-thirds rule):
Hunchback west (1,2) 2/3 -> 3/6, out; Preta east (14,12) 2/3 -> 2/6, out; Preta south (8,16) 1/3 -> 4/6, in;
UrbanMech west (0,16) 1/1 -> 3/4, in. The other 51 of the 54 split starts kept their side (every 2-of-3 south cul-de-sac start
4/6). The six corner (15,16) starts filled from one game: south Hunchback 3/5, UrbanMech 3/5, Preta 1/5 (kept), east
Hunchback and UrbanMech 5/7 (cut), Preta 1/7.

**Even splits** (the director's stop condition, per start): six starts end at exactly 3 of 6 -- Hunchback north (6,0),
west (0,3), (1,2); Preta north (6,0), south (12,16); Trebuchet north (6,0) -- and two at 3 of 5 (south (15,16) of the
Hunchback and UrbanMech). By the committed rule they stay in the zone. Only Preta south (12,16) and the two (15,16) are
on the default strip. In each of the six even splits one stationary hex parks in both games, one in neither and one
in one of two (Preta (12,16): against (15,1) 2 / 2, (8,0) 0 / 2, (1,0) 1 / 2): she parks against part of the opposite
strip, and on one hex the outcome is a coin.

**The "known parking spot" clause** (dropped in design change 2). The drop was not blind to its effect: the 256
older Java games had already been tabulated with and without the clause when it was dropped (the evidence file
predates commit `8a9ced1` by 78 s). The director kept the result because the user's rule is "leave out where Java
shows her parking", and at the one default-strip start the clause decides, Preta south (8,16), all 4 no-contact
games are parking: 3 end in the cul-de-sac, the fourth paces between two spots for 34 rounds and ends on (14,13).
The two lists:

- **A** (the file, no clause): 57 start / strip pairs, 21 on the default south strip.
- **B** (with the clause: a parked game must also end in the cul-de-sac, (1,15) or the north-west bowl): 47 pairs,
  south 20. It removes Preta south (8,16) and, off the default strip, Hunchback west (0,13) and east (15,14)
  (15,16), UrbanMech west (0,16) and its five east-edge starts (they end on the east edge (15,6) .. (15,9) or at
  (9,3) / (11,4)).

Off the default strip, some no-contact games are not parking: Hunchback west (0,13) has two games that sit 2 hexes
from the unit behind a building; UrbanMech west (0,16) one of three; six UrbanMech east games loiter. Those starts
must be re-judged before any config uses `swap_start_sides` or `deploy_axis: ew` on Downtown (`docs/TODO.md`
T-751).

**How large the Java sample is.** A seed-2 repeat reproduces its seed-1 game's outcome (parked or not) in 145 of 161
(start, stationary hex) pairs: Java's Princess is close to deterministic from a given start against a given hex, so
the real sample per start is its 3 stationary hexes, not its 6 games.

**Starts judged on too few games (review).** `java_split` asked for repeats only at exactly 3 games, so corner
starts with 4, 5 or 7 games were judged without them (UrbanMech west (0,16) cut at 3 of 4). The rule is now: every
start within one game of the threshold (one of its games going the other way would change the verdict) has at
least 6 games. Three starts fall short and keep their present verdict until played (`docs/TODO.md` T-750; 9 seed-2
games, no JVM in the review): Hunchback south (15,16) 3 / 5 and UrbanMech south (15,16) 3 / 5 (kept), UrbanMech west
(0,16) 3 / 4 (cut).

### Sim (measured, `8a9ced1`)

Against the earlier cells on `716c0d3` (same k, streams, seeds): Downtown Hunchback 18 of 11,880 games differ (one
hex's count), Jenner 476 / 14,220 (6 hexes), Trebuchet 90 / 11,880 (19), Preta 549 / 23,760 (35; north (12,0)
0.30 -> 0.22), UrbanMech 717 / 28,440 (10), **Locust 12,299 / 23,760** (67 hexes; south (10,15) 0.35 -> 0.53,
(11,16) 0.36 -> 0.53, (13,16) 0.36 -> 0.46, which asked Java about two new starts: 0 / 3 each; not traced, the merged
P4 rules / bridge port). BattleForce 2, Woodland, Desert Mountain 2: every count identical, 3-300 games per cell
differ after contact. Grasslands: the Preta cell has every count identical but 72 of 22,642 games differ (after
contact), so by the design the other three cells were re-measured too: every count identical again (24 .. 69 games
per cell differ after contact); all 28 cells of the file are on `8a9ced1`. Nothing off Downtown is cut (the decision is
Downtown's); sim shares >= 1/2 off Downtown, none asked of Java: BattleForce 2 Hunchback north (2,0) (3,0) (4,0)
0.53; Desert Mountain 2 west strip, Hunchback (0,1) 0.50, (1,0) 0.74, (1,1) 0.53, Trebuchet (0,1) 0.50, (1,0) 0.53,
UrbanMech (0,0) 0.53, (0,1) 0.50, (1,0) 0.56, (1,1) 0.53 (the Desert standoff of
`2026-12-04-desert-princess-parking.md`); Woodland and Grasslands none.

**Sim against Java** on the asked starts: the sim's share and Java's parked fraction agree in direction on most, with
these exceptions (`docs/TODO.md` T-713): UrbanMech north (5,0) sim 0.93, Java 2 / 6; Trebuchet west (1,1) 0.87
vs 2 / 6; Preta south (11,16) / (13,16) 0.68 vs 2 / 6; the other way, UrbanMech west (0,16) 0.43 vs 3 / 4 and the
Hunchback's east (15,16) 0.51 vs 5 / 7. The sim measures against 100 stationary hexes, Java against three, so part of
this is the sample; the rest is not traced.

### Against the predictions

1. South strip: the 20 predicted starts are cut, every 2-of-3 south repeat ended at 4 of 6 (confirmed), but the
   Preta also loses (8,16) (1 of 3 parked, then 3 of 3 more): one start more than predicted (21, not 20).
2. North / west / east: the north-west group is cut for all four units, the east-edge UrbanMech starts and Hunchback
   (15,14) too (confirmed); not predicted: Hunchback west (0,13), east (14,13) (15,13) (15,16), UrbanMech east (15,16)
   and west (0,16), (1,0), (1,2); Trebuchet west keeps (1,1).
3. Sim: Downtown shares moved by < 0.05 on every hex but 11 (confirmed except the Locust, whose games changed for
   half its starts); Woodland / Desert counts reproduce exactly, their games not all (after contact; the prediction
   said exactly).

### Checks

Parity gate (`outcome_parity.py gate --workers 4`, tree `30bc6b6`, 61 cells, 25,000 sim games): 12 groups, the same
12 with the same verdicts as master's run on `581f10b` (`2026-12-16-port-t601-bridges.md`): BRANCH Princess Downtown
Locust, Preta, Trebuchet, UrbanMech, Woodland Preta, UrbanMech; MOVED dual Jenner BattleForce 2, Princess Downtown
Hunchback, Jenner BattleForce 2 `park3-13`, Jenner Woodland `park6-5`, Trebuchet Woodland, UrbanMech BattleForce 2.
Cause of all 12: T-581 (the accepted table's old-Java references); this branch changes no sim rule (its gate games
start on fixed hexes; the zone data does not reach them). Accepted table not re-recorded.
Game hashes: the zone change moves `preta_downtown` 3, `urbie_downtown` 8, `urbie_downtown_rlphys` 8 (19 / 320) and
`urbie_downtown_long`, `urbie_downtown_rlphys_long` 8 each (16 / 88), nothing else; re-recorded on `a239cdc`,
compiled and pure Python identical. Re-recorded again on the merge with master `7476de8` (`0591e75`): against
master's references exactly those 35 games plus `locust_bf2_long` seed 1002 differ, which already differed on master
(one fall from a bridge deck in it: master's skid fall from a deck's height, `05075f7`; with that rule off the game
is unchanged); compiled and pure Python identical. The unit test had replayed only each long cell's first seed and
missed it: it now replays all 8 of its three long cells, and the sim-rule branch checklist (CLAUDE.md) runs
`game_hash.py check` on both references.

**Checkpoints on changed zones.** The Preta and UrbanMech Downtown `sb1125` checkpoints were trained on the old
south zones and now evaluate on the new ones (their configs have `exclude_passive_opponent_starts: true`):
`cnn-mir-preta-downtown-sb1125__9401__20261128_072121`, `cnn-mir-preta-downtown-sb1125__9402__20261128_073750`,
`cnn-mir-urbie-downtown-sb1125__9401__20261128_113430`. `survey_table.py` does not compare an eval's zones with its
run's training zones (`docs/TODO.md` T-752). `tests/test_princess_hazard.py` (review follow-up): the end states of Java's 79
paths with a building step, left out of the rank comparison until now, are rank-exact too (Downtown pins +79).
Unit suite 4,392 passed (870 s, `-n 3`); validation 361 passed (1,296 s, `--trace-workers 2`); ruff clean.

## Conclusion

The file now records the user's rule: per Downtown strip and opponent unit, the starts with at least three Java
games, two thirds of them 40 rounds without contact, with [parked, games] beside each asked hex and the sim's
measurement beside every hex. Default configs (opponent south) lose 21 starts (12 before): the UrbanMech's six
cul-de-sac starts and three Preta starts are new. Configs with `swap_start_sides` or `deploy_axis: ew` lose the
north-west and east-edge starts as well (36 more). Configs saved before the key existed still load with it off.
Training-facing: Downtown Preta and UrbanMech opponent zones change (game-hash cells `preta_downtown`,
`urbie_downtown*`), the Hunchback's and Trebuchet's south zones do not. The old-rule switches
(`pre_merge` `unmoved` / `posture` / `bsteps` / `longrange`, `pre_tie_port`) are gone: the file is re-measured on
the merged sim, and `tests/test_passive_starts.py` reproduces two of its hexes with no switch.

## Next steps

- `docs/TODO.md` T-713: the starts where the sim's share and Java's parked fraction disagree (table above); replay
  the Java games in the sim on the same stationary hexes to find the first differing decision.
- Open for the user: the six even 3-of-6 splits stay in the zone by the committed rule; more Java games (cheap, 30 s
  each) would only move the line on a coin. The "known parking spot" clause would drop Preta south (8,16) and, off the
  default strip, nine starts (list B above).
- `docs/TODO.md` T-750: the 9 Java games of the three starts within one game of the threshold below 6 games.
- `docs/TODO.md` T-751: re-judge the off-strip starts whose no-contact games are not parking before a
  `swap_start_sides` / `deploy_axis: ew` Downtown config.

## Earlier measurement (sim `716c0d3`; superseded by the results above)


**Interim (2026-12-16).** The coordinator held the close-out: branch `port-t601-bridges` (Princess's
building-collapse check without the mover's weight; a bridge rule) moves Downtown and BattleForce 2 games, so the
Downtown cells are to be re-measured once on the merged sim. No JSON written, no test re-pinned yet. Records
(gitignored): `runs/princess_starts_p6_716c0d3/` (28 cells, one stream), `..._ext/` (Downtown streams 1 .. 9 / 19),
`..._merged/` (the two merged with the tool's `merge`), `runs/p6_java/` (256 Java games),
`runs/princess_starts_p6_p4cmp_0bda53f/` (fix-p4 comparison), scripts and tables `runs/analysis/p6/`.

**Sim, sim `716c0d3`, Downtown at 10 / 20 streams.** The rule cuts one hex: UrbanMech south (0,16) (Java-confirmed
start; 0.84, parked). The cul-de-sac groups no longer separate by 0.3: Hunchback south 0.78-0.86 against (9,16)
0.52 (and 0.45 below it), Trebuchet 0.71-0.93 against (6,15) 0.52, UrbanMech 0.82-0.90 against (9,16) 0.53, Preta
0.92 / 0.63-0.72 / 0.52-0.53. At one stream the Hunchback's six were cut ((9,16) 0.44): the cut turns on single
hexes near 0.5. Nothing is cut off Downtown (no Java parking hex there).

**Java (megamek `6463b6e96d`, one game per stationary hex, `runs/p6_java/`).** From every cul-de-sac start of the
Hunchback (6), Trebuchet (5 of 6; (9,15) 0 / 3) and UrbanMech (7), Princess parks on (9,12) / (10,12) / (10,13)
in 2 of 3 games (the third, against the east end of the north strip, sees the RL unit in round 3, as in the
sim); the UrbanMech from (0,16) parks on (1,15) 3 / 3; controls (3,16) do not park. Java does not contradict the
sim on the cul-de-sac.

**fix-p4-rules reaches pre-contact play.** Princess's physical scoring (`melee.physical_options`) is only called
at effective distance <= 1 after movement, where the line-of-sight table has sight for every adjacent pair on all
five boards: 0 calls before contact in 98,604 recorded games. But Princess falls before contact (skids, 945 of
7,596 Downtown games, 74 BattleForce 2, none on Woodland / Desert), and the pilot-damage roll after a fall is
changed: master `716c0d3` + `fix-p4-rules` (detached merge `0bda53f`) against master on the Downtown and
BattleForce 2 cells at one stream: 30,228 games, 72 differ after contact, 2 in contact (Downtown Trebuchet west
(1,12) and east (15,4) against (15,2) / (1,1)): her pilot falls while unconscious, the merged branch's
automatic failure adds a pilot hit and the games split.
