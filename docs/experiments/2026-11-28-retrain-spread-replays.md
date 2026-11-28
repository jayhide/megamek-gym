# Retrain spread replays: the Jenner column split and Locust Woodland −13.2

Date: 2026-11-28 · Status: in-progress
Git: entry written at megamek-gym `a83f4b8`; games played from a clean worktree at `66b3f73`
(the retrain's deploy head; sim `632bfc5`, `git diff 632bfc5..66b3f73 -- megamek_gym/` empty).
No JVM, no training.

BACKLOG rows: "Jenner column spread: replays" and "Locust Woodland −13.2 and the Jenner Desert /
Grasslands drops on the retrain". Source cells: [scoreboard retrain](2026-11-25-scoreboard-retrain.md),
`BASELINES.md` section for sim `632bfc5`.

## Question

On the retrain (one training seed per cell), the Jenner mirror rose on BattleForce 2 / Downtown
(90.6 / 90.4, +17 / +15, 7–8-round games) and fell on Desert Mountain 2 / Grasslands (58.0 / 61.4,
−12 / −10), and Locust Woodland fell 13.2 (74.1). Is there a unit-level rule effect (heat: the
Jenner over-fire row, [firing headroom](2026-11-25-firing-headroom.md)), a board effect (range on
the open boards) or a learned pathology visible in how the games are played — or nothing a
replay can tell from a training-seed outcome? Downtown carries an unported skid rule
([skid cells](2026-11-28-skid-cells.md)); the Jenner Downtown cell is read with that flag.

## Hypothesis and prediction

The drops against the 2026-11-13 column are mostly the sim (fire control = Java's, pilot damage,
Princess's candidate paths between the two columns), not the retrain: the old checkpoints of the
same cells, frozen on `632bfc5`, score at or below the retrained ones (as all four staleness cells
did, +18 to +46). The Jenner's heat profile is a unit fact and the same on every board, so it does
not explain a board split. **Predicted outcome: no unit-level or learned signature separates the
falling cells from the rising ones; the split is board × sim; a second training seed is low value.**

## Design

Greedy replays, `tools/analysis/mirror_draw_diagnosis.py`'s per-game classification
(`analyze_game`) plus a scratch per-game profile (end-of-round heat, shutdowns, weapons and heat
per firing round, firing distance after movement, movement type, falls / prone rounds per side,
kill cause per side), own config of each checkpoint, **500 games, env seeds 1000–1499**, 4
processes, one torch thread each.

| Arm | Checkpoints (`latest.pt`) |
|---|---|
| R (retrained, sim `632bfc5`) | `cnn-mir-jenner-{woodland,desert,bf2,downtown,grass}-sb1125__9401`, `cnn-mir-locust-woodland-sb1125__9401`; control cell that did not drop: `cnn-mir-locust-bf2-sb1125__9401` (−2.3) |
| F (old column's checkpoints, frozen, replayed on `632bfc5`) | `cnn-mir-jenner-{woodland,desert,bf2,grass}-reach__9401`, `cnn-mir-locust-woodland-reach__9401` (Downtown left out: its old zones differ) |

## Decision rule (per falling cell: Jenner Desert, Jenner Grasslands, Locust Woodland)

0. Sanity: R's replay win share within ±5 of the cell's 2 × 1000 eval, else the replay is not the
   cell and nothing below is read.
1. **Learned shortfall**: F − R ≥ +6 win points on the same 500 seeds → the retrain converged
   below a policy that exists on this sim → a second training seed is worth box time for the cell.
   F ≤ R + 2 → the drop against the old column is in the sim, not the training (the cell is harder
   under `632bfc5` rules); the drop alone does not justify a second seed. In between: inconclusive.
2. **Unit-level / mechanism signature** (R of the falling cell vs R of the Jenner's rising cells,
   BattleForce 2 and Woodland; for the Locust, vs Locust BattleForce 2): any of
   - heat: share of RL end-of-round heat ≥ 10 higher by ≥ 0.10, or RL shutdown rounds per game
     ≥ 2× and ≥ 0.3 higher;
   - range: mean RL firing distance ≥ 1 hex longer;
   - kill cause: one cause's share of the RL unit's losses differs by ≥ 15 points;
   - falls: RL prone rounds per game ≥ 2× and ≥ 1 higher;
   names the mechanism and becomes a proposed rule / behaviour row instead of a seed.
3. Neither 1 nor 2 → **nothing a replay distinguishes from a seed outcome**; a second training
   seed is the only remaining arm, priority set by how much the cell matters.

The rising Jenner cells (BattleForce 2 / Downtown, ~90 %, 7–8 rounds) are described with the same
profile (how the quick wins happen), not scored against a rule.

## Runs

(scratch outputs under the experimenter's scratchpad; not kept in `runs/`)

## Results

## Conclusion

## Next steps
