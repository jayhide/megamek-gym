# Faster pathfinding under a game-log hash gate

Date: 2026-11-26 · Status: in-progress
Git: megamek-gym branch `fast-pathfinding` off master `56321d0` (sim = master's sim commit
`632bfc5`); no Java.

## Question

How much faster can the sim's movement enumeration be made while every game stays bit-identical,
and by which technique (tighter Python, numba, Cython / a C extension)? BACKLOG row "Compiled /
optimised pathfinding under a game-log hash gate"; sized in
[2026-11-26-training-efficiency.md](2026-11-26-training-efficiency.md) §2 / §5.

## Hypothesis (written before optimising)

Prior from the efficiency entry (a prior, not a result): the four movement enumerations are
34–62 % of the Locust / Jenner / Preta step and `movement._facing_bfs_deque` holds ~30 % of the
Locust step in its own body; a compiled search at 5–10× would make the Locust / Jenner step
1.4–1.8× faster.

What I expect:
- **Tighter Python** (locals instead of attribute lookups, per-search precomputed per-hex entry
  tables for the board checks now made per step — bridge / building weight, the blocked hex,
  bridge deck, water PSR —, the Pareto check inlined, `heapq` without the 13-field tuples'
  comparisons where the sequence number already decides): **1.5–2.5× on the search, 1.15–1.35× on
  the Locust / Jenner step**, no new dependency. The Java-PQ port (`_java_pq_push` / `_pop`, pure
  Python sift loops) is the worst-hit part and has the most to gain from being inlined.
- **numba / Cython**: 5–10× on the search body, but the search returns Python tuples of paths and
  dicts keyed by tuples, which a compiled kernel must build back up; I expect the end-to-end gain
  over tightened Python to be smaller than the kernel's (~1.2–1.5× more on the step), at the cost
  of a dependency or a build step.

## Decision rule

- **Gate**: a variant counts only if `tools/validation/game_hash.py check
  tests/data/game_hashes.json` reports IDENTICAL on all 296 reference games (37 cells: the six
  units × five boards of the scoreboard retrain, plus east-west deploy, jump-as-action, sprint on
  two boards, 1v2, and the Princess-reply oracle on two boards) and the unit suite (and the
  validation suite, for anything it covers) passes unmodified. Reference recorded on the
  unmodified sim `632bfc5` and committed before any optimisation commit.
- **Merge as is**: a gated pure-Python variant that makes the Locust / Jenner step ≥ 1.10× faster
  (median of interleaved repeats, spread quoted).
- **Dependency decision**: a compiled variant that adds ≥ 1.15× on the step over the best
  pure-Python one; reported with its install / build / warm-up / fallback cost, not adopted here.
- **Close the row**: nothing gated reaches 1.10× on the step.

## Setup

- Gate tool: `tools/validation/game_hash.py` (`record` / `check` / `time`), test
  `tests/test_game_hash.py`, reference `tests/data/game_hashes.json`. The policy is a seeded
  random choice among the legal (hex, facing) actions; each game's digest covers every step's
  action, reward, flags, observation bytes and masks, every move list the sim's enumerations return
  as the game calls them (RL legal moves, enemy reach list, Princess's candidate and validated
  paths, the reply oracle's `RoundPaths`), and the final `round_log`. Deterministic across
  processes and `PYTHONHASHSEED`.
- Gate sensitivity (on `632bfc5`, 4 games × 4 cells): Java-PQ equal-key sift order changed → 16 / 16
  games differ; walk / run output tie to the later path → 11 / 16; Pareto deque accepting
  equal-hex candidates → 12 / 16.
- Timing: `game_hash.py time` (same seeded games, no hooks), workstation, Python 3.10.

## Results

## Conclusion

## Next steps
