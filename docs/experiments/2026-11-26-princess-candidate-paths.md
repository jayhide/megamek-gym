# Princess's candidate paths: Java's own enumeration, not the RL move list

Date: 2026-11-26 · Status: in-progress
Git: megamek-gym `c16c798` (branch `princess-candidates`), megamek `be722c034f` + the `rl.debug.paths` dump

## Question

The sim's Princess ranks the paths of the RL legal-move list (`movement.enumerate_moves`: per hex
and facing a walk and a run path per pass, always the stand-still path, fall tolerance 0.3). Java's
Princess ranks the paths her own enumerator produces (`PathEnumerator.recalculateMovesForWorker`):

- forward pass at run MP, backward pass at **walk** MP, each `LongestPathFinder`
  → `getLongestComputedPaths()`: the **last** path of each node's deque (one per hex and keyed
  facing: the most hexes moved, hence usually the run path; no walk variant where a longer path
  reaches the node; the empty stand-still path only if nothing longer returns to her start node);
- a prone unit's stay-prone path and its rotations (`PronePathFinder`);
- jump paths (`ShortestPathFinder` one-to-all from `START_JUMP`, `getAnyTypeMaxJumpMP`);
- filtered by `isMoveLegal()` and stacking;

and then `PathRanker.validatePaths` before ranking, which the sim does not have at all (read from
the source while writing this entry, not measured yet): **`validRange`** (in weapon range of the
closest enemy at the start: every path that ends out of range is dropped; not in range: every path
that ends further away), building collapse, and a **fall tolerance of 0.75** (`fallShameIndex / 20
+ 0.5`), where the RL list uses 0.3. If no ranked path has expected damage she re-ranks under
`MoveToContact` (long-range paths).

How much of the measured movement gap is this? Whole games, sim `2222747` vs Java: her hexes moved
per round 4.56 vs 4.06 in the Preta mirror (z +10.3), run share 78.5 vs 61.2 % and MP used 8.17 vs
6.97 in the Jenner mirror; the Preta Woodland cell reads 13.1 % RL wins vs Java 19.0 %
(`2026-11-26-preta-cell-split.md`, final-reading addendum of `2026-11-25-princess-tie-break.md`).
`2026-11-25-princess-path-scores.md` found the unmoved-enemy estimate carries choice flips yet moves
whole games ≤ 2 points, so the candidate set is not assumed to be the whole overshoot.

## Hypothesis and prediction

The candidate set differs in both directions (the RL list has walk variants and the stand-still
path Java's Princess never holds; Java's set has paths the RL list lacks, `KNOWN_HEXES`), but the
direction of the *run overshoot* is not what a "one longest path per node" set predicts on its own:
dropping walk variants from the sim's set would raise her run share, not lower it. So the
prediction is split:

- Same-state (pre-port): Java's chosen path is absent from the sim's set in a few percent of
  decisions (the fixture had 4 + 2 of ~700); most disagreement is "present but outranked", i.e.
  scoring (unmoved-enemy estimate, herding) and — new here — the validation filter, which removes
  candidates the sim keeps.
- The sim's ranker picking from Java's ranked list closes **less than half** of the same-state
  hexes-moved and run-share gap; the larger part needs the open score rows.
- Whole games after the port: Jenner run share and Preta hexes moved move toward Java by less than
  half of the gap; no cell moves outside 5 points.

One line seen before this was written (smoke run of the dump, one Jenner game): `nIn=597
nRanked=20` in round 3 — validation can remove most of her paths. That is why `validatePaths` is in
the scope of the measurement.

## Decision rule (committed before the comparison is read)

Pre-port, on real-Princess decisions with her full candidate lists (new dump, below), same state
on both sides. Per unit, over the decisions where she stands and is engaged:

- `G` = (sim's pick from the sim's current list) − (Java's pick): mean hexes moved, run share, MP.
- `C` = (sim's ranker picking from **Java's ranked list**) − (Java's pick).
- explained share `E = 1 − C / G` (reported with G; meaningless where |G| is within its SE).

1. `E ≥ 0.5` on hexes moved for the Preta and on run share for the Jenner → the candidate set
   (enumeration + validation) is the main cause; port and expect the whole-game gap to close by
   half or more.
2. `0.2 ≤ E < 0.5` → a part; port (exactness is wanted anyway), and the score rows stay the main
   suspects for the rest.
3. `E < 0.2` → not the cause of the overshoot; port only as far as it is cheap, and say so.

Also reported whatever the branch: how often Java's chosen path is absent from the sim's set vs
present but outranked; set differences by mode, MP and hexes moved; what `validatePaths` removes;
how often she is not `Engaged`.

Post-port, whole games (`outcome_parity.py`, 1,000 sim games × six Woodland mirrors, scripted RL
side vs Princess, against the pooled Java reference of the final-reading addendum):

- **confirmed** if the Jenner run-share gap (17.3 pp) and the Preta hexes-moved gap (0.50) both
  close by ≥ half and no cell ends further than 5 points from Java;
- **partly** if one of them does, or both by 20–50 %;
- **rejected as the cause** if neither moves by 20 % — the port then stays for exactness and the
  gap goes back to the score rows.
- A cell that moves **away** from Java to beyond 5 points is reported as such, not tuned.

Step speed: `tools/bench/bench_sim.py` before / after; a slowdown of more than ~20 % of env steps/s
is a finding for the director, not traded against exactness here.

## Setup

- Java dump: `rl.debug.paths` (megamek `RLDebug.paths()`, off by default; `MEGAMEK_RL_DEBUG=paths`):
  `Princess.rlPathsDump` logs per move decision `[rl-paths-state]` (round, her state and MP,
  behaviour type, max range, fall tolerance, the enemies as she sees them), `[rl-paths-in]` (the
  list handed to the ranker) and `[rl-paths-ranked]` (the ranked set in order, rank and expected
  damage); a path record is `x,y,facing,mp,hexes,movement type,jumping,prone,legal,steps`.
- Collector: `tools/validation/princess_path_states.py` (scripted RL side of `outcome_parity.py`
  vs the real Princess, forced withdrawal off, Woodland, the default start hexes, a new JVM per
  game).
- Sim code on branch `princess-candidates` (worktree), measurements from it at named commits.

## Runs

(filled as they finish)

## Results

## Conclusion

## Next steps
