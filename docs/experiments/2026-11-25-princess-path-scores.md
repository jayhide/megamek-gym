# Princess's path score, sim vs Java, term by term on the same state

Date: 2026-11-25 · Status: in progress
Git: megamek-gym `2d9854d` (clean worktree; `megamek_gym/` identical to `33eb912`, i.e. **before** the
own-kick-credit port in flight in the shared tree), megamek `81194c0c13` (main checkout, not
rebuilt)

## Question

On real-Princess decisions rebuilt from Java games, Java's chosen path scores 5–10 below the sim's
best on the sim's own scoring in 26–42 % of decisions (`2026-11-25-princess-heat-decomposed.md`,
`2026-11-25-princess-tie-break.md`), and after the tie-break port the sim's Princess still runs
where Java's walks or jumps. Against the pooled Java reference (`2026-11-25-java-reference-cells.md`)
the scripted RL side wins +10 to +14 points more often in the sim in four of six Woodland mirrors:
the sim's Princess is the easier opponent. Which terms of the path score (`BasicPathRanker.rankPath`
against `princess.score_move_parts`) differ on the same state and path, how often, by how much, and
which difference changes her choice most often? Not a fix.

## Instrument

- **Decisions**: the Java collection that grows the Trebuchet / Jenner / Locust / UrbanMech reference
  cells (below) also records, per game, Princess's decision states
  (`princess_tie_states.extract_decisions` on the RL client's observations) and every key=value of
  her `[rl-princess-debug]` line (chosen path: `fallMod`, `successProb`, `myFiring`, `myPhysical`,
  `damageExpTotal`, `braveryMod`, `aggressionMod`, `herdingMod` with its anchor `friendsX/Y`,
  `facingMod`, `movementMod`, `utility`, `closestRange`, …) and her `[rl-princess-top]` lines (first
  five paths of her ordered set, partial terms) from that game's slice of the JVM log.
- **Sim side**: on each state the sim enumerates her moves as the game does (RL unit blocking; the RL
  unit's reachable hexes when it has not moved; herding `None` as `Game._select_opponent_move`
  passes in 1v1), and a scratch transcription of `score_move_parts` returns each term (asserted
  equal to `score_move_parts` on every move). Java's move is matched by hex, facing, mode and hexes
  moved (fallback: hex and facing).
- **Per term**: share of decisions where Java's and the sim's value on Java's path differ (> 0.015),
  mean difference.
- **Flip share per term**: replace the sim's term by Java's rule on every move, where Java's value
  can be rebuilt for any path from the logged inputs or the Java source (herding with Java's logged
  anchor; damage at range 0; enemy kick; …); count the decisions where that changes whether Java's
  move is in the sim's best-rank tie (net = gained − lost, share of all decisions). A term whose Java
  value exists only on the chosen path is reported by its difference alone.
- **Whole games**: for the top one or two terms by net flip share, a scratch patch in a worktree;
  `tools/validation/outcome_parity.py` sim-only, `princess` arm, six Woodland mirrors, 600 games per
  cell, same seeds as an unpatched arm of the same worktree, against the pooled Java reference.

Development: the instrument was written on 27 decisions of a 4-game smoke collection (Jenner)
before this rule was fixed; they are not part of the sample.

## Decision rule (fixed before the decision sample is read)

A term is a **pre-retrain fix** when both hold:

1. its net flip share is ≥ 5 % of decisions pooled over the four units (or ≥ 8 % in one unit), and
2. its scratch patch moves the RL win share toward the pooled Java reference by ≥ 3 win points
   (paired difference against the unpatched arm, |z| ≥ 2) in at least two of the four cells the sim
   over-reads (Trebuchet, Preta, Jenner, Locust), without moving Hunchback or UrbanMech away from
   Java by more than 3.

Net flip share 2–5 %, or a whole-game size of 1.5–3 points: **listed**, to go with the next batch of
Princess fixes, not blocking the retrain. Below both: no. A term with a large flip share whose patch
moves whole games < 1.5 points is reported as a choice difference that does not matter for wins.
The own-kick credit (`myPhysical`) is another agent's port in flight: its differences are counted
and reported, not patched or sized here.

## Java reference cells (second task)

Protocol R of the java-reference entry: main `../megamek` `81194c0c13`, reused JVMs through the
persistent reset, forced withdrawal off, tool at `2d9854d` (Java path byte-identical to `4a57ede`),
3 lanes, ports 30000–30279, seeds 150–849 in 100-seed blocks, units interleaved; 700 games per
cell on top of the 300 stored + fresh ones → 1,000 per cell. Results go to that entry's addendum.

## Runs

## Results

## Conclusion

## Next steps
