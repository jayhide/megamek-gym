# Port of upstream Princess's water estimates (T-334, T-351), on the merged terrain rank-term sets

> **Bottom line** — *Princess water estimates ported (T-334, T-351)* · kind `sim-port` · verdict `in-progress`
> **Q:** Does porting upstream's water-entry forgiveness and water hazard make the water set's fall and hazard terms Java's?
> **A:** Running.

Date: 2026-12-16 · Status: in-progress
Git: megamek-gym branch `port-t334-water` (merge `4cf6414` of `princess-integ` `db76f1e` + the terrain set `4ed9eb2`, then the port), megamek `39282d3e55`

## Hypothesis

On the merged tree (posture and hold credit in) the water set's `successProbability` / `fallMod` (155 / 132 decisions
off, moved / unmoved) and `damageExpectedPath` (140 / 113) are upstream's water rules the sim lacks: the water-entry
roll forgiven by max(0.30, 0.95 − 0.20 (depth − 1)) in the path success probability (`PathRanker.getMovePathSuccessProbability`,
read by `validatePaths` and `fallMod`), and the rewritten `waterHazard` (breach weight 1000 for head / CT only, 50
elsewhere; locations submerged only when prone weighted by the raw water-entry fall probability, jump table for a jump
landing; the stand-still path in water pays the certain breaches). Ported as Java writes them, all three terms become
`MATCHES` on the water set except decisions owned by other named lines (T-453's single PSR decision, T-452 / T-451 /
T-410 in the totals), the bravery / total / utility counts fall by the same decisions, the ranked set's `Java extra` /
`sim extra` on water shrink (the tolerance reads the forgiven probability), and the 25 BattleForce 2 open-set utility
mismatches owned by T-334 (23 hazard, 2 forgiveness) go to 0. Downtown's success probability stays T-454's apart from
pool entries.

Decision rule: a term is ported when its pin is `MATCHES` or its remaining count is owned by another line whose cause
is shown on the residual decisions; a residue with no owner gets a new T- line.

## Setup

Java: megamek `39282d3e55`, `megamek/src/megamek/client/bot/princess/`. Measured: the three terrain sets
(`tests/test_princess_rank_terms_terrain.py`) and the BattleForce 2 open set (`tests/test_princess_rank_terms.py`,
`bf2`), every number below re-measured on the branch.

## Results

## Conclusion

## Next steps
