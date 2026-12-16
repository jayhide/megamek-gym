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

Pending.
