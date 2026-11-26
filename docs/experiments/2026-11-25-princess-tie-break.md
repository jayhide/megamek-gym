# Princess's tie-break between equally ranked paths, ported

Date: 2026-11-25 · Status: in-progress
Git: megamek-gym `bfadbcf` (before), megamek `d395ccd52c` (stored Java records)

## Question

The heat decomposition (`2026-11-25-princess-heat-decomposed.md`) found that the sim's path
ranker scores a median of 20 moves exactly equal to its best, and `princess.select_move` takes the
first of them in enumeration order (move 0 is standing still), where Java's Princess orders ranked
paths with `RankedPath.compareTo` in a reverse-ordered `TreeSet` and takes `first()`. The sim's
Princess stands in 22 % of rounds against Java's 10 % and jumps in 1.5 % against 15.5 % (Jenner
mirror, Woodland). Port Java's ordering wherever the sim ranks Princess's moves and measure how
much of the gap in her movement it closes, and what remains.

## The rule (Java source)

- `PathRanker.rankPaths` (`PathRanker.java:124`) collects every ranked path in
  `new TreeSet<>(Collections.reverseOrder())`; `getBestPath` (`:286`) is `first()`, i.e. the
  greatest path under `RankedPath.compareTo` (`RankedPath.java:88–108`):
  1. `rank` (the utility), higher first;
  2. `path.getHexesMoved()` (`MovePath.java:1245`: the last step's `distance` — hexes entered by
     forward / backward / lateral steps; turns, getting up and standing still add 0; a jump counts
     the hexes of its path, which in every one of the 842 jumps in the stored Java records equals
     the straight-line displacement), more first;
  3. `expectedDamage` (`BasicPathRanker.java:1087`: `damageEstimate.getMaximumDamageEstimate()`,
     firing + physical damage the path's own unit could do, the term inside `braveryMod`), more
     first;
  4. `hashCode() > 0 ? 1 : -1` — never 0, so the set never drops a path as a duplicate. The hash
     (`RankedPath.hashCode`, `HashCodeBuilder` over the `MovePath`, whose hash in turn covers its
     `MoveStep`s and a `HashSet` of step types, neither with a content hash) is an identity hash:
     a fresh, effectively random sign per path per decision. The comparison is not antisymmetric,
     so which of the fully tied paths ends up `first()` depends on the order Java inserted them and
     on the red-black tree's shape (a new path passes the current front-runner only if that one's
     sign is ≤ 0, and every tied node on its way down agrees). The sim enumerates moves in a
     different order than Java does, so this is not reproducible; any stand-in is a modelling
     choice (open decision, below).

## Port

Keys 1–3 exactly; for key 4 a stand-in, isolated in one function
(`princess.tie_break_key`): a 64-bit hash of the move's content and a per-game seed, i.e. a uniform
random pick among the moves still tied after keys 1–3, from a stream separate from the dice (the
seed is derived from the game RNG's state at `reset()` without drawing from it). Seeded dice
replays and dice-order-pinned tests keep their roll sequence; the reply oracle (`reply.py`), which
calls the same ranking on a hypothetical state, reproduces the pick of the live game. Applied in
`select_move`, `rank_moves` (so `opponent_move_epsilon` / top-k orders the same way) and
`reply.predict_replies`.

## Hypothesis and prediction

Keys 1–2 do most of the work: among tied moves Java takes one that moves, so the stand share
closes. Jumps are rarely the most-hexes move (a jump's hexes moved is its displacement, a run to a
nearby hex can be longer), so key 2 alone leaves jumps low (the scratch patch: 5.2 %); the random
key 4 adds only those jumps tied with a ground move on hexes moved and expected damage.

Predicted (Princess side, Jenner mirror, 2,000 sim games against the stored 400 Java games):
stand share within 3 points of Java's 10 %; jump share 4–10 % (Java 15.5 %); movement-heat gap
|ΔM| ≤ 0.25; run share above Java's 61 %. The fixture check finds no decision in which a move tied
with Java's chosen one on rank outranks it on keys 2–3, except where the sim's and Java's scores of
those moves differ (scoring, not the tie-break).

## Decision rule (committed before any result)

On the Princess side of the Jenner cell, sim (after) − Java:

- **Closed**: |Δ stand| ≤ 3 points with |z| < 3 and |ΔM| ≤ 0.25 → the tie-break is the cause of
  the stand gap; what remains in jumps / runs is listed and attributed by the fixture check
  (tied-set membership of Java's move) to path scoring (the "Princess path scores outside the
  ties" row) or to the stand-in for key 4.
- **Partly closed**: the stand gap shrinks by ≥ half but not to 3 points → report, look at the
  remaining stand decisions in the fixture before calling it scoring.
- **Not closed**: the stand gap shrinks by less than half → the port is wrong or the cause is
  elsewhere; stop and report.

One other unit's cell (Hunchback mirror, Woodland, no jump jets) and the RL side's win share are
read alongside, not decided on.

## Setup

- Instruments: the heat entry's scratch runner (`pheat/run_pheat.py`, sim arm, from clean worktrees
  at the before and after commits) against its stored Java records (400 games, megamek
  `d395ccd52c` + heat hook, forced withdrawal off); `tools/validation/outcome_parity.py` sim-only
  against the stored withdrawal-off Java cells (`runs/outcome_parity/leg-removal-after/`).
- Fixture: real-Princess decisions rebuilt from Java Jenner games (`same_state.py`'s extraction),
  checked in as a stored trace with the test.

## Results

(pending)

## Conclusion

(pending)
