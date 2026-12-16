# Re-collection P2: Princess hazard, readiness and sprint sets on the merged Java

> **Bottom line** — *P2 re-collection: hazard, readiness, sprint sets on merged Java* · kind `validation` · verdict `measured`
> **Q:** Do the merged sim's water hazard, weapon readiness and sprint rules match the merged Java once the old-Java fixtures and `pre_merge` switches go?
> **A:** Java's hazard walk 77,972 / 77,972 paths; ranks exact on 327 of 382 hazard decisions, 145 / 153 readiness, 631 / 636 exact-cell sprint decisions. Residues pinned T-620..T-625; kick fixture deleted.

Date: 2026-12-16 · Status: concluded
Git: megamek-gym branch `recollect-p2` (on master `7938737`), megamek `6463b6e96d` (main, the merged upstream)

## Question

T-208 package P2: replace the old-fork Princess decision sets `princess_hazard_states`,
`princess_readiness_states` and `princess_sprint_states` with merged-Java data, compare the merged sim
with no `pre_merge` / `merged_*` switch, pin each exact mismatch with an owner, and delete
`princess_sprint_kicks` (upstream removed the kick-only estimate).

## Collection

All from live Java (`--megamek-dir=../megamek`, leased port blocks, workstation jobs, at most 4 JVMs).
Raw files: `runs/princess_paths/recollect-p2-6463b6e96d/`.

- **Hazard + readiness, one collection** (`hz_b.json.gz`): `princess_range_cache.py collect`, 17 scenarios
  (the 16 water scenarios of the hazard set plus `wood`, Woodland 8,1 / 8,16, for readiness) x 6 units x 4 seeds:
  408 games, 4,391 decisions, 1,816 s wall at 4 lanes. Each decision now carries Java's combat posture
  (`[rl-rank-posture]`, new in `princess_hazard_states.parse_hazard_lines`); without it ~148 decisions were off on
  posture alone. A first batch without posture (`hz_a`, 1,793 s wall) was discarded.
- **Sprint** (`sprint/<cell>.json.gz`): `tools/validation/princess_sprint_states.py` (`princess_path_states.py`
  with a leased port and her posture per decision), the 17 cells of the old fixture with the same starts, seeds, games
  and injected states: 192 games, 1,200 decisions, 998 s wall.
- JVM time: about 3.1 JVM-hours in all, 1 h of it the discarded posture-less batch (budget 2.5 h).

Fixtures: `princess_hazard_states.json.gz` (`build --per-cell 5 --zero-per-cell 1 --exclude wood`: 389 decisions
with a water hazard + 91 without, 480), `princess_readiness_states.json.gz` (`range_cache build`: 166),
`princess_sprint_states.json.gz` (`--compact --no-heatmap`: all 1,200).

## Results

**Hazard** (`test_princess_hazard.py`): Java's value from Java's own steps by the upstream rule (certain and
fall-contingent breaches, head / CT 1000, the empty path's standing hazard, a jump's landing on the jump table):
77,972 of 77,972 paths (9,224 with a hazard; 13 rule controls, each sensitive). The sim's decision, long-range paths
built at first use: BattleForce 2 207 of 232 compared decisions rank-exact, Downtown 120 of 150; 2 behaviour not Java's.
The 55 off by owner: T-625 24 (no hot spots stored: the test's `MoveToContact` search goes to the far edge),
T-623 12, T-620 9 (all of `HAZARD_DIFFERS`), T-621 7, T-622 3.

**LOS** (`test_princess_los_state.py`): expected damage per stored path, 23,092 dry exact, 19,942 prone / water
exact, 8 off (3 Preta decisions, T-623); the six controls unchanged in kind.

**Readiness** (`test_princess_readiness.py`): readiness rebuilt = Java's on all 166; 145 of 153 compared rank-exact,
residues T-621 (deeplt Jenner s3, 6) and T-623 (2).

**Sprint** (`test_princess_sprint.py`): exact cells (Woodland, Desert Mountain 2, prone, kick, Woodland gyro)
631 of 636 compared decisions; the 5 named exceptions are T-065 (2, sim-only Jenner jumps onto level 5) and T-068
(3, gyro success-probability cache), each the same with the option off. Counted cells: 320 of 479; unit paths
(T-624: 65 + 53 Downtown, 25 BattleForce 2, 5 gyro_bf) and long-range / behaviour / rank residues (T-572).
Controls: option off → 12 long-range lists differ (c1_wood_park), a prone unit's 10 decisions lose their sprint turns;
pre-port sprint scoring → 26 rank differences.

## Coverage before → after

- Hazard: 412 → 480 decisions; 67,622 → 77,972 paths, 7,161 → 9,224 with a hazard; prone-start water-roll
  decisions 10 → 8.
- Readiness: 171 (20 readiness / 151 range 0) → 166 (12 / 146 / 8 stale).
- Sprint: 1,186 → 1,200 decisions; sprint decorations in exact cells 33,285 → 7,487, sprint paths ranked exact
  729 → 195, Java picks a sprint 91 → 5 (upstream's exposure penalty and no own damage: she sprints far less);
  own damage on a sprint path 57 → 0 by rule.
- Lost: the kick fixture (13 sprint paths next to a moved enemy with Java's own / enemy kick guesses; the physical
  estimates on sprint paths are covered by `test_princess_rank_terms.py`'s sprint set); stale-crew decisions in the
  sprint set 11 → 0 (the rebuild is still used on the hazard set, deepinlt Preta s0 r4); the per-decision long-range search comparison in the
  sprint test (search inputs are `test_princess_longrange.py`'s); T-064 / T-067 situations do not recur.

## Addendum: on the integrated tree (`integ-1216c`, with `t640-roof-steps`)

Re-measured after merging P1 and the roof-step / collapse-margin port (T-640 / T-641); every move is toward Java.
The replays now share P1's `reconstruct.seat_at_decision` (hazard, LOS state, readiness, sprint) and
`board_at_decision` (hazard set; it stores no `bstate`, so the board file's: no count moved by either); the sprint
test's own `_decide` replaced `test_princess_longrange._decide` (the pre-merge search, no other user).

- Hazard: rank-exact decisions BattleForce 2 207 → 208, Downtown 120 → 129; end states exact with a hazard
  5,158 → 5,159, without 36,346 → 36,349 and 14,519 → 14,589; `RANK_OFF` 55 → 45 (T-621 7 → 0, T-623 12 → 10,
  T-625 24 → 23); `NO_TERM_FAULTS` 7,588 → 7,589. All ten come back with the collapse margin put back on her jump
  list (T-641's cause). T-621 deleted.
- Readiness: every rank exact 145 → 151 of 153; end states 7,393 → 7,404, exact 7,325 → 7,382; `RESIDUES` loses
  deeplt Jenner s3's six (T-621).
- LOS state: unchanged.
- Sprint, counted cells: unit paths Downtown 65 + 53 → 0, BattleForce 2 25 → 19, gyro_bf 5 → 2 (T-624); decisions
  ok c1_dt_park 51 → 115, c1_dt_eng 38 → 90, c1_bf_park 110 → 113, c1_bf_eng 90 → 93, gyro_bf 31 → 34. The Downtown
  decisions now compared add residues to T-572 (c1_dt_eng: long-range list 3 → 5, unit-paths ranked set 0 → 2,
  rank 0 → 2, behaviour 3 → 0; c1_dt_park long-range list 0 → 1). Exact cells unchanged.

Review follow-ups on the same branch: `test_princess_sprint`'s `test_stale_crew` deleted (no stale-crew decision in
the merged set, so it passed vacuously; the rebuild stays, used by the hazard set); `test_princess_readiness`
`TestRuleSensitivity` replaces the deleted "merged rule differs" controls without `pre_merge.py`: hold credit
zeroed 17, closing incentive zeroed 130, physical estimates zeroed 31, unmoved discounts off 37 decisions not
rank-exact (2 with the true rules); `test_princess_candidates` pins the Downtown enumeration residues per decision
and cause; `test_pathfind_exhaustive` covers her jumps from inside buildings without the collapse margin
(Downtown: 575 of 1,995 ground-floor cases, 78 of 133 building hexes, change).
