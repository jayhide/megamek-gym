# Princess rank terms, term by term against the new Java: the validation set for the rank-term ports

> **Bottom line** — *Princess rank-term validation set (open boards)* · kind `validation` · verdict `prepared`
> **Q:** Can each upstream rank-term port (T-214, T-330, T-331, T-332, T-213) be verified alone against new-Java decisions, term by term?
> **A:** Yes: 973 decisions, 849 replayed; every off term is explained by its audited cause on every path. T-214 is separable alone; T-331 needs T-330 + T-332 + T-213 for an exact hold; utility only after all five.

Date: 2026-12-16 · Status: concluded (tests first; nothing ported)
Git: megamek-gym branch `rank-term-set` (from master `1a2373b`), megamek branch `rl-rank-term-dump` `3954a1b63b` (from main `39282d3e55`)

## Question

The upstream Princess audit ([2026-12-16-upstream-princess-audit.md](2026-12-16-upstream-princess-audit.md)) lists
the changed rank terms. User rule (2026-12-15): write the validating tests first, so each port goes to a narrower
agent that works against a failing test. Needed: Java's score per ranked path broken down by term, a stored
decision set, and a test whose per-term status is explicit.

## Setup

- **Java dump** (`rl.debug.paths`, megamek `rl-rank-term-dump`, 4 files, +178 lines, logging only):
  `BasicPathRanker.rlRankTerms` re-sums the utility from its 13 terms in `rankPath`'s order and must equal it bit for
  bit; `rlEnemySplit` splits the enemy estimate into weapon and physical parts (recomputed, checked against the
  estimate used); the closing incentive's premium × proximity is checked against the value used. Per ranked path
  `[rl-rank-terms]` (36 fields: `BasicPathRanker.RL_TERM_FIELDS`), per decision `[rl-rank-posture]` (posture,
  resolver's last answer and closing-window history, positions, centroid). `PostureResolver` gains two read-only
  accessors. No assertion fired in any of the collections.
- **Set** (`tools/validation/princess_rank_terms.py`): `outcome_parity` engage policy vs the real Princess, fixed
  starts (8,1) / (8,16), six units mirrored; Woodland 8 games per unit (476 decisions), Desert Mountain 2 6 per unit
  (497). BattleForce 2 has water and a bridge: not in this set. Fixture `tests/data/princess_rank_terms_open.json.gz`,
  1,068 kB, 973 decisions; kept paths per decision: Java's first 20, every stand-still path, 30 spread over the ranked
  order, up to 10 physical and 10 sprint paths (Java ranks 600-1,200 paths per decision on the new Java). Also the
  unmoved enemy's potential end positions (`[rl-phys-enemyends]`).
- **Sim side**: `princess.score_move_parts(..., parts=dict)` fills the sim's terms under Java's names; read-only.
  Game-hash check `tests/data/game_hashes.json` IDENTICAL in compiled and `MEGAMEK_PURE_PYTHON_PATHFIND=1` forms.
- **Test** `tests/test_princess_rank_terms.py` (no JVM, ~6 s): each (field, moved / unmoved) is `MATCHES`, `KNOWN`
  (exact on named decisions) or `PENDING(T-nnn)` (must still mismatch; fails when it matches everywhere: move it to
  `MATCHES`). Residual checks hold before and after each port: a pending term differs only where its audited cause is
  active.

## Results (measured, open fixture; decisions mismatching / compared, moved | unmoved)

Replay: 849 decisions compared; left out 88 not Engaged (her long-range list), 17 her unit already moved, 13 fell
(stored state after her move), 6 stale lists; 4 kept Java paths are not sim candidates.

| Field | moved | unmoved | Status | Owner |
|---|---|---|---|---|
| successProbability, fallMod, damageExpectedPath, closestEnemyDistance, mutualSupportMod, movementMod, crowding, selfPres, sprintExposurePenalty, aerospace, offBoard | 0/445 | 0/404 | MATCHES | — |
| myAttackFiring | 2/445 (6 paths) | 356/404 | KNOWN / PENDING | T-079 (divided lines (10,5)/(4,5), (14,7)/(8,7)) / T-332 |
| rlEnemyFire (enemy weapon estimate) | 1/445 | 179/404 | KNOWN / PENDING | T-079 / T-332 |
| myAttackPhysical | 159/445 | 0/404 | PENDING / MATCHES | T-213 |
| rlEnemyPhys (threat; unmoved: flank kick) | 161/445 | 0/404 | PENDING / MATCHES | T-213 (T-336 not seen) |
| damageExpectedTotal | 161/445 | 179/404 | PENDING | T-213 / T-332 |
| braveryMod | 182/445 | 384/404 | PENDING | T-213 / T-332 |
| aggressionMod | 189/445 | 210/404 | PENDING | T-330 |
| closeRangeIncentive | 415/445 | 389/404 | PENDING | T-214 |
| facingMod | 405/445 | 365/404 | PENDING | T-214 (square-up only) |
| positionHoldMod | 44/445 | 34/404 | PENDING | T-331 |
| combatPosture (DEFEND on 452 of 973 decisions) | 189/445 | 210/404 | PENDING | T-330 |
| utility | 433/445 | 403/404 | PENDING | all five |
| her pick among the sim's best keys | 477 of 849 differ | | PENDING | all five (+ T-335 ties) |

Inputs (the sim has none; all PENDING with their owner): `rlClosePremium`, `rlCloseProximity`, `rlMelee`,
`rlSquareUp` (T-214); `combatPosture`, `rlCurDist` (T-330); `positionQuality`, `rlHeatSinkBoost`, `rlHeatSinkHex`
(T-331); `rlMoveDiscount`, `rlTerrainDiscount`, `rlConcealment`, `rlConcealmentEdge`, `rlPartialCover` (T-332).

Every mismatch is the audit's cause (residual checks, all paths): aggression differs only under DEFEND with her
current distance ≤ 15 (Java 0 there); facing only where she squares up; the unmoved estimates are Java's bit for bit
once Java's discount is applied (sim × `rlMoveDiscount`, sim × `rlTerrainDiscount`); the physical terms only on
adjacent paths; the hold credit only on zero-hex paths. The 13 decisions with no active cause have utility exact on
every kept path.

## Separability (first reading)

Active causes per compared decision (kept paths): T-214 on 804 of 849; T-214 alone 146, T-214 + T-332 150,
T-214 + T-330 + T-332 186, T-214 + T-330 99, T-213 + T-214 79; T-332 alone 9, T-330 alone 5, T-331 alone 2,
T-213 alone 2, none 13.

- **Separable alone (their own fields go green without the others):** T-214 (closing incentive + facing: reads
  distance and max damage only, both matching; square-up reads only its own incentive), T-332 (unmoved fire
  estimates and the hex labels), T-213 (moved physical terms), T-330 (aggression, posture; posture needs per-game
  state: the test's `_sim_posture` is the hook).
- **Coupled:** `braveryMod` / `damageExpectedTotal` = T-213 on moved, T-332 on unmoved. `positionHoldMod` reads the
  posture (cap 0.8 / 0.4) and the bravery inputs (quality = P × damage × boost − damage taken): exact only with
  T-330 + T-332 + T-213 in; posture is DEFEND on 119 of the 419 credited paths. `utility` and her pick need all five
  (and T-335 for ties).
- **Recommendation:** port T-214 first (largest, alone, 146 decisions become utility-exact); T-332 and T-213 next, in
  parallel (disjoint subsets: unmoved / moved); T-330 with its game state; T-331 last. A narrower T-331 check is
  possible before the others: the hold formula on Java's own `positionQuality` / `combatPosture` (add it with the port).

## Not done (stop at the first complete reading, per the assignment)

Water board (BattleForce 2: T-334, hazard), Downtown, the sprint set (T-333): collector supports `--tacops-sprint` and
any board; each is one `collect` + `build` + a `FIXTURES` entry with its own `STATUS` pins. MoveToContact decisions
(88) are left out: their long-range list is `test_princess_longrange`'s.

## Discrepancies outside the audit

- T-390: the sim's potential end positions of the unmoved RL Jenner on Desert Mountain 2 include jump landings
  Java's enumerator lacks: (3,9) / (3,10) (level 5, from level 0 with jump MP 5) in Desert Jenner seed 1 round 4,
  (3,12) facing 5 in seed 1 round 7; Java's set is a strict subset. No term of this set changes (the flank kick
  matches everywhere).
- Divided-line LOS (T-079) on two more Woodland pairs; already accepted.

## Next steps

1. The porters of T-214 / T-332 / T-213 / T-330 / T-331 work against `tests/test_princess_rank_terms.py`.
2. Water / Downtown / sprint sets with the same collector (T-334, T-333 own their pins).
3. T-390 (jump landings), S.
