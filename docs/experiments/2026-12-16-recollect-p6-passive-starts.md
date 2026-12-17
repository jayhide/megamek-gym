# Re-collection P6: passive opponent starts on the merged sim and the merged Java

> **Bottom line** — *P6 re-collection: passive opponent starts, merged sim and Java* · kind `validation` · verdict `in-progress`
> **Q:** Which opponent start hexes does the merged sim's Princess never fight from, and does the merged Java's Princess park there too?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym branch `recollect-p6` (on master `4cdafd3`), megamek `6463b6e96d` (main, the merged upstream)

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
  end hex of every game is still stored, and the entry reports which cut starts end elsewhere than the three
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

## Results

**Interim (2026-12-16; not final).** The coordinator held the close-out: branch `port-t601-bridges` (Princess's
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
