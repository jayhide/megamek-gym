# Princess rank terms on water, building and sprint games against the new Java: the validation sets for T-334 / T-333 / T-338

> **Bottom line** — *Princess rank-term sets: water, Downtown, sprint* · kind `validation` · verdict `prepared`
> **Q:** Can the water, building, sprint, long-range and facing-5 changes of the upstream Princess audit be pinned term by term against new-Java decisions?
> **A:** Yes: 3 sets, 990 / 1,153 / 649 decisions; every off term pinned to an owner (T-334 water fall terms 155 / 132, T-444 Downtown PSR, T-440 long-range destinations new). T-336 holds: closed.

Date: 2026-12-16 · Status: concluded (tests first; nothing ported)
Git: megamek-gym branch `rank-term-set-terrain` (from `princess-integ` `d0d76d8`: T-214, T-332, T-213 ported), megamek branch
`rl-rank-term-dump` `3954a1b63b` (no Java change)

## Question

The open-board set ([2026-12-16-princess-rank-term-set.md](2026-12-16-princess-rank-term-set.md)) pins the rank-term
ports on Woodland and Desert Mountain 2. The audit's water (T-334, T-351), long-range wading (T-337), building and heat
map (T-338), sprint (T-333) and facing-5 (T-336) rows act only on boards or options that set does not reach. Wanted: the
same per-term pins there, so each port goes to an agent with a failing test.

## Setup

- **Collector** `tools/validation/princess_rank_terms.py` (additions, open-board fixtures unchanged): per decision the
  building CF changed since the game's start and the rubble (`bstate`, from the round's observation); `build --hazard`
  (also up to 10 paths with `damageExpectedPath` > 0), `--all-ranked` (Java's whole ranked set as packed records),
  `--heatmap` (the logged friendly heat map); a second start pair's decisions carry `cell`; `collect` leases a port block.
- **Sets** (`outcome_parity` engage policy vs the real Princess, six units mirrored, seeds from 0; 228 games, about 70
  minutes at 4 JVMs):
  - `water`: BattleForce 2, 8 games per unit from (8,1) / (8,16) and 8 from the west starts (2,1) / (3,16) beside the
    river; 990 decisions, 1,444 kB.
  - `downtown`: City (Downtown), 10 games per unit; 1,153 decisions, 1,277 kB (its depth-1 / depth-2 pool at (7,7) /
    (7,8) is the only deep water on the sim's boards).
  - `sprint`: Woodland with `tacopsSprint`, 10 games per unit; 649 decisions, 1,021 kB.
- **Test** `tests/test_princess_rank_terms_terrain.py` (no JVM): the open module's replay, with the game's sprint option,
  the building CF applied to the replay board and her validated paths scored first (`validate_paths` refills the
  success-probability cache as the game does: scoring the raw candidates instead put 11 BF2 decisions off). Each
  (set, field, moved / unmoved) is `MATCHES` or `PIN(n, "T-nnn", ...)`: exactly *n* decisions off, failing on any
  change. `test_mismatches_only_where_their_cause_acts` holds each mismatching path to a class its owner reads (water
  entered or stood in, a building, a sprint, the unmoved enemy's end set differing, the RL unit in a building) or to a
  named decision.

## Results (measured; decisions off / compared, moved | unmoved)

Left out (counted, `FILTER`): water 89 not Engaged, 19 fell, 16 her unit moved, 10 stale lists, 88 kept Java paths not
sim candidates (5 decisions); Downtown 365 not Engaged, 28 a building fell (the replay's LOS table is the board file's),
15 fell, 14 stale, 8 her unit moved, 1 with no kept path a candidate, 329 kept paths not candidates; sprint 87 not Engaged, 4 stale, 4 her unit moved, 3 fell, 16 kept paths not candidates.

| Field | water (856) | Downtown (722) | sprint (551) | Owner |
|---|---|---|---|---|
| successProbability, fallMod | 155/491 \| 132/365 | 78/228 \| 168/494 | 0 \| 0 | T-334 (water entry; T-443 one path) / T-444 (Downtown off water) |
| damageExpectedPath (hazard) | 140 \| 113 | 48 \| 48 | 0 \| 0 | T-334, T-351 (jumps into water); T-038 (building hazard, unported); T-443 |
| myAttackFiring | 0 \| 2 | 1 \| 19 | 1 \| 1 | T-441 (end set); T-443; T-079 (sprint set: Woodland's divided line) |
| rlEnemyFire | 0 \| 2 | 1 \| 13 | 0 \| 0 | T-441; T-443 |
| myAttackPhysical | 0 \| 0 | 24 \| 0 | 0 \| 0 | T-213 (RL unit in a building: absolute levels) |
| rlEnemyPhys | 4 \| 4 | 0 \| 42 | 0 \| 1 | T-442 (moved threat), T-410 / T-441 (end sets) |
| damageExpectedTotal | 142 \| 115 | 49 \| 84 | 0 \| 1 | the above |
| braveryMod | 196 \| 147 | 87 \| 135 | 1 \| 1 | the above + the success probability |
| closestEnemyDistance, closeRangeIncentive, rlCloseProximity, rlMoveDiscount | 1 \| 0 | 0 \| 0 | 0 \| 0 | T-443 (one stored position) |
| sprintExposurePenalty | 0 \| 0 | 0 \| 0 | 0 \| 0 (unit paths) | T-333 |
| aggressionMod, combatPosture | 233 \| 200 | 116 \| 165 | 148 \| 114 | T-330 |
| rlCurDist | 491 \| 365 | 228 \| 494 | 321 \| 230 | T-330 (the sim has none) |
| positionHoldMod | 73 \| 45 | 11 \| 22 | 57 \| 42 | T-331 |
| positionQuality, rlHeatSinkHex / rlHeatSinkBoost | all \| all / 344 \| 250 | all \| all / 159 \| 416 | all \| all / 244 \| 163 | T-331 |
| every other term and input | 0 | 0 | 0 | — |
| utility | 351 \| 284 | 180 \| 311 | 177 \| 136 | all of the above |
| her pick among the sim's best keys | 245 of 856 | 151 of 722 | 168 of 551 | all of the above (+ T-335 ties) |
| ranked set (validatePaths) differs | 83 of 856 | 269 of 722 | 3 of 551 | T-334 (PSR tolerance), T-444, candidate-path gaps |

- **Water (T-334, T-351)**: every fall-term mismatch but one decision's is a path that enters water or starts in it: Java
  forgives the entry roll (0.9958 for 0.916 at depth 1 = 1 − 0.05 × the fall odds). Every hazard mismatch is a water
  path: walking entries, stand-stills in water ("in water"), and jumps into water (606 + 941 jump paths), where Java's
  fall odds use the jump branch (T-351).
- **Downtown**: the success probability is off on paths with no water or building step as well (T-444, new): a
  same-cache-key sim candidate carries Java's value on only 216 of 1,018 off paths, so the cache order alone does not
  explain it. The hazard's building paths are T-038's unported term. The moved physical choice is off only with the RL
  unit in a building (T-213's open absolute-level part), the unmoved estimates and flank kick only where the sim's
  potential end set of the RL unit differs from Java's (T-441, new: 193 of 494 unmoved decisions).
- **Sprint (T-333)**: her unit paths hold no sprint on either side (Java's searches and the sim's stay at run MP;
  sprints are her long-range list's decorations), so the unit-path pins match on every sprint term. On her long-range
  list (`test_long_range_list_terms`: Java's kept paths found among the sim's list built from Java's destinations;
  2,908 of 3,756 kept paths, 1,303 sprints) the exposure penalty is off on 57 of the 60 decisions with a kept sprint
  path (Java −250, the sim none; 1,295 of 1,303 paths), the only sprint term off. A sprint's own damage is 0 on both
  sides on every path (the sim's sprint movement discount is 0, `princess.py` `_ATTACKER_MOVEMENT_MOD`). On the
  water / Downtown lists the off terms are T-334 / T-444 / T-038 and a few single-decision distance, closing and fire
  terms (T-440).
- **Heat-map hot spot (T-338)**: from the logged map the sim's hot spot differs from Java's anchor on 5 water, 5
  Downtown and 1 sprint decisions, all with several entries at the top rating (the only place the bound acts); same on 536 + 810,
  4 + 4 tied ones agree. The port has its failing test (`test_hot_spot`).
- **Collapse (T-338)**: not separable here: the ranked set differs on 269 Downtown decisions, dominated by T-444's
  probabilities reaching the 0.75 tolerance.
- **Long-range search (T-337, T-440)**: on MoveToContact decisions Java's destination set is the enemy's hex and ring on
  only 13 of 103 water and 87 of 377 Downtown searches; the rest are a board edge or scattered hexes (the open set too: 44
  rings, 31 edges, 8 others of 83). Where it is a ring the order differs (10 of 13, 87 of 87). Of the paths compared,
  the one ground path that wades differs (T-337), as does one that does not (water); the other 104 ground and jump
  paths agree.
  T-440 (new) owns the destinations; T-337's port is pinned behind it.
- **Facing 5 (T-336)**: Java's unmoved end sets hold facing 5 on 399 of 404 (open), 94 of 100 (bf2), 341 of 365
  (water), 494 of 494 (Downtown) decisions; the sim's sets hold it too (equal where compared) and its flank kick
  matches Java's on every decision without another cause. Dropping the sim's facing-5 ends moves the flank kick off
  Java's on 24 / 14 / 30 / 11 / 22 (sprint) decisions (`test_flank_kick_reads_facing_5`): the alignment is proved by the term. T-336
  closed.

## Not done

- The collapse rule (T-338) alone: needs Downtown decisions where only `willBuildingCollapse` differs; T-444 first.
- Prone submerged locations and the breach weights (T-334): in the hazard pins, not separated from the entry odds (few
  prone or armorless water decisions).
- No term ported, no seeded test re-pinned, no parity gate (out of scope).

## Next steps

1. T-334 + T-351 against the water pins (largest: 155 / 132 decisions' fall terms, 140 / 113 hazards), S-M.
2. T-444 (Downtown success probability, 246 decisions) before any Downtown port: it moves bravery and the ranked set.
3. T-440 (long-range destinations) before T-337; T-441 (end sets), T-442, T-443.
4. T-333's penalty (57 decisions on the long-range list, S) and T-338's hot-spot fix (11 decisions, `test_hot_spot`):
   the smallest, alone.
