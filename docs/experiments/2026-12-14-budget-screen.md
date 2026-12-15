# Budget screen: which scoreboard cells would a 6M budget help?

> **Bottom line** — *Budget screen: which cells would 6M help* · kind `diagnostic` · verdict `rejected`
> **Q:** Does an end-of-training curve statistic of the 3M scoreboard runs predict which cells gain from 6M, and which cells without a 6M run does it flag?
> **A:** No 6M file: the draw slope finds 1 of the 4 cells that gained at 6M (rho -0.10, 10 cells). End draw share >= 0.20 splits them (fitted, all Desert) and flags none of the other 20 cells (max 0.14).

Date: 2026-12-14 · Status: concluded 2026-12-14 — **branch 2, no cell flagged**: the assigned draw-slope statistic does
not predict the 6M gain (1 of 4 gainers), the end draw share separates the 10 measured cells but flags none of the 20
others; no "6M on named cells" file is supported. Decision rule committed (`58b8311`) before any statistic of the 20.
Git: megamek-gym `c91bb47` + this entry's commit (tool and docs only). megamek: not used (no JVM). Offline, read-only:
TensorBoard event files and eval records of stored box runs under `runs/`; no game played, no training. Workstation,
4 processes. New tool: `tools/analysis/budget_screen.py` (`validate`, `screen`).

## Question

Direction D-006 (from [budget 6M](2026-12-04-budget-6m.md), BACKLOG-archive [B-376](BACKLOG-archive.md#b-376) /
[B-413](BACKLOG-archive.md#b-413)): the end-of-training *win* slope did not predict which cells gain from 6M (ρ 0.10
over eight cells), and the one decisive gainer of that file, Locust Desert, was the one whose training *draw* share was
still falling (−0.19 / M). The user decided today against a whole-scoreboard retrain and wants the box spent on focused
pushes; a short list of cells where 6M is predicted to pay is one candidate. Question: does a curve statistic of the 3M
runs separate the cells that gained from 6M from those that did not, and which of the cells without a 6M run does it
flag?

## Records and statistics

- **3M runs**: the scoreboard's `sb1202` (Woodland, Desert Mountain 2, Grasslands N/S, Grasslands E/W) and `sb1130`
  (BattleForce 2) runs, seeds 9401 / 9402, 6 units × 5 boards = **30 cells**. **6M runs**: every `b6m` run, seeds 9401 /
  9402 (Locust Desert's 9403 left out for symmetry): the eight cells of [budget 6M](2026-12-04-budget-6m.md) and Preta /
  UrbanMech Desert of the [desert standoff](2026-12-06-desert-standoff-scope.md) file 98 — **10 cells** with a 6M result,
  **20 without**.
- **Curve statistics** (per run, then two-seed mean): training outcome shares of `charts/game_outcome` (sampling policy,
  every training episode) in 20 windows of the run's `total_timesteps`; *slope* = least-squares slope per 1M steps of the
  last five windows (2.25–3M) for draw / win / loss; *end draw* = the last window's (2.85–3M) draw share. The budget
  entry's statistic, same windows (its Locust Desert values reproduced: draw −0.188, win +0.168 two-seed means).
- **Outcome**: greedy eval records of the run's final checkpoint (eval seeds 1 + 2, 2 × 1,000 games, the scoreboard
  protocol; 6M Preta / UrbanMech Desert on their own box evals, not the `loss_anatomy` games). Δ = 6M two-seed mean −
  3M two-seed mean. **Gainer** = ΔW ≥ T = 4.0, the budget entry's per-cell threshold (two-seed mean vs two-seed mean,
  run SD 1.51); Δ(W − L) reported beside it.

## Validation (measured; the 10 cells with a 6M result)

`budget_screen.py validate` (3M statistics; outcomes per cell, % of 4,000 games per arm):

| Cell | draw slope / M (9401, 9402) | win slope / M | end draw | 3M W / D | 6M W / D | **ΔW** | Δ(W − L) | gainer |
|---|---|---|---|---|---|---|---|---|
| Locust Desert | **−0.188** (−0.117, −0.259) | +0.168 | 0.31 | 60.95 / 20.9 | 77.60 / 2.0 | **+16.65** | +14.4 | yes |
| UrbanMech Grasslands N/S | −0.037 (−0.040, −0.034) | +0.041 | 0.16 | 70.20 / 11.2 | 72.42 / 9.1 | +2.22 | +2.3 | no |
| UrbanMech Woodland | −0.023 | +0.045 | 0.06 | 77.47 / 5.2 | 77.30 / 4.6 | −0.17 | −1.0 | no |
| Locust Woodland | −0.011 | +0.076 | 0.01 | 76.60 / 0.4 | 79.90 / 0.5 | +3.30 | +6.6 | no |
| Locust Grasslands E/W | −0.006 | +0.075 | 0.02 | 79.32 / 0.8 | 81.33 / 0.6 | +2.00 | +3.8 | no |
| Preta Desert | −0.001 (+0.019, −0.021) | +0.034 | 0.22 | 64.03 / 20.8 | 75.32 / 12.6 | **+11.30** | +14.4 | yes |
| UrbanMech Desert | +0.001 (+0.016, −0.014) | +0.026 | 0.29 | 54.10 / 33.2 | 68.12 / 13.1 | **+14.03** | +7.9 | yes |
| Preta Woodland | +0.002 | +0.050 | 0.05 | 80.95 / 4.5 | 83.85 / 4.1 | +2.90 | +5.4 | no |
| Jenner Desert | +0.006 | −0.007 | 0.02 | 62.32 / 2.0 | 65.35 / 2.2 | +3.02 | +6.3 | no |
| Hunchback Desert | +0.014 (+0.010, +0.018) | +0.022 | 0.21 | 56.65 / 28.0 | 60.80 / 23.3 | **+4.15** | +3.6 | yes (by 0.15) |

Spearman over the 10 cells (sign: + = the statistic points at a gain; draw / loss slopes negated): draw slope ΔW
**−0.10**, Δ(W − L) +0.04; win slope −0.07 / +0.19; loss slope −0.26 / −0.15; **end draw +0.67 / +0.39**.

- **The draw slope is not a predictor.** At −0.10 / M it flags 1 of the 4 gainers (Locust Desert) and no non-gainer; the
  other three gainers (Preta, UrbanMech, Hunchback Desert, ΔW +11.3 / +14.0 / +4.2) have flat draw curves (|slope|
  ≤ 0.014). Its rank correlation with the gain is nil. Locust Desert's falling draws were one case of a wider pattern,
  not the pattern.
- **The end draw share separates the 10 cells perfectly**: the four gainers end at 0.21–0.31, the six non-gainers at
  ≤ 0.16 (the greedy draws the same way: 20.8–33.2 % vs ≤ 11.2 %). That is weak evidence, said plainly: (1) the
  threshold is fitted on these 10 cells after seeing them; (2) all four gainers are Desert Mountain 2 cells and so is
  only one non-gainer (Jenner, 2 % draws): board and draw share are confounded, and the statistic cannot be told apart
  from "Desert cell with a draw plateau"; (3) part of the link is arithmetic: a cell with 20–33 % draws has room to turn
  draws into wins, and Δ(W − L) shows it (UrbanMech / Hunchback Desert gain +14.0 / +4.2 W but only +7.9 / +3.6 W − L;
  their losses rise too); (4) Hunchback Desert is a gainer by 0.15 points, on one seed. With 4 positives and 6
  negatives a perfect split by chance with a pre-chosen statistic has p = 1/210, but the statistic was picked from four
  looked at, and the confound is not tested by these data at all.
- Non-gainers' ΔW: −0.2 to +3.3, mean +2.2 (the budget entry's "small gain almost everywhere"), the prior for an
  unflagged cell.

## Decision rule for the screen (committed before computing any statistic on the 20 cells without a 6M result)

On each of the 20 cells, from its two 3M seeds:

- **S1 (the assigned statistic)**: two-seed mean draw slope ≤ −0.10 / M and both seeds negative.
- **S2 (the validated one)**: end draw (two-seed mean of the last window) ≥ **0.20**, the midpoint of the validation gap
  (0.16 / 0.21 rounded). The greedy draw share ≥ 15 % is read beside it as a check; a disagreement is reported, not
  resolved.

Reading:

1. **Propose a "6M on N named cells" file** only for cells flagged by S1 or S2, with S2-only cells described as
   predicted by a statistic whose evidence is four Desert cells; expected gain for a flagged cell from the validation
   (gainers +4 to +17 W, +4 to +14 W − L), cost = 2.12 × its measured 3M training lane-h (budget entry's ratio).
2. **No cell flagged** → the screen supports no 6M file: the remaining cells' expected gain is the unflagged prior,
   about +2 W per cell (−0.2 to +3.3), below T in every single cell; D-006 closes without a follow-up direction.
3. A flagged cell off Desert Mountain 2 is the first test of the board confound: if one exists it is the most
   informative cell of a proposed file.

**Prediction** (before the screen): S1 flags nothing (the budget entry's reading of the 48 `sb1202` runs found no
second cell below −0.1; BattleForce 2 not yet read); S2 flags 0–2 cells. The only Desert cell left is the Trebuchet
(greedy draws 7 %, carried over from the [desert standoff](2026-12-06-desert-standoff-scope.md) R1 records), so the
most likely outcome is branch 2.

## Screen (measured after `58b8311`; the 20 cells without a 6M result)

`budget_screen.py screen` (defaults: `--base sb1202,sb1130 --long b6m --seeds 9401,9402`), sorted by draw slope;
W / D = greedy two-seed mean (% of 4,000 games); 6M cost = 2.12 × the cell's measured 3M training lane-h (`run.json`
`elapsed_seconds`, the budget entry's 6M / 3M ratio carried over).

| Cell | draw slope / M (9401, 9402) | win slope / M | end draw | W | D | S1 | S2 | 6M cost (lane-h) |
|---|---|---|---|---|---|---|---|---|
| UrbanMech Grasslands E/W | −0.018 (−0.003, −0.033) | +0.055 | **0.14** | 74.15 | 9.7 | – | – | 30.4 |
| UrbanMech BattleForce 2 | −0.011 (−0.018, −0.005) | +0.019 | 0.05 | 79.15 | 3.0 | – | – | 11.9 |
| Locust Grasslands N/S | −0.006 (−0.000, −0.011) | +0.049 | 0.03 | 80.65 | 0.9 | – | – | 40.2 |
| Hunchback BattleForce 2 | −0.006 (−0.002, −0.009) | +0.031 | 0.03 | 80.97 | 2.0 | – | – | 12.5 |
| Preta Grasslands E/W | −0.004 (−0.014, +0.005) | +0.051 | 0.04 | 81.15 | 3.8 | – | – | 33.2 |
| Hunchback Grasslands N/S | −0.004 (−0.005, −0.003) | +0.026 | 0.02 | 78.78 | 2.0 | – | – | 26.9 |
| Preta BattleForce 2 | −0.004 (−0.002, −0.005) | +0.052 | 0.02 | 88.30 | 1.3 | – | – | 21.5 |
| Trebuchet Desert | −0.003 (−0.008, +0.001) | +0.024 | 0.05 | 75.55 | 6.0 | – | – | 14.5 |
| Jenner BattleForce 2 | −0.002 (−0.003, −0.001) | +0.031 | 0.03 | 72.38 | 1.8 | – | – | 26.3 |
| Jenner Woodland | −0.002 (−0.004, +0.001) | +0.026 | 0.02 | 77.32 | 2.1 | – | – | 21.4 |
| Hunchback Woodland | −0.002 (−0.002, −0.001) | +0.026 | 0.02 | 78.40 | 2.4 | – | – | 13.1 |
| Jenner Grasslands E/W | −0.001 (−0.002, −0.001) | +0.015 | 0.02 | 64.33 | 1.9 | – | – | 38.3 |
| Trebuchet Woodland | −0.001 (+0.001, −0.002) | +0.025 | 0.02 | 86.70 | 1.7 | – | – | 15.5 |
| Trebuchet Grasslands E/W | +0.000 (−0.001, +0.001) | +0.029 | 0.03 | 84.72 | 2.4 | – | – | 31.4 |
| Hunchback Grasslands E/W | +0.002 (+0.003, +0.000) | +0.021 | 0.02 | 80.30 | 1.5 | – | – | 32.0 |
| Jenner Grasslands N/S | +0.002 (−0.002, +0.005) | +0.033 | 0.02 | 66.45 | 1.7 | – | – | 34.5 |
| Trebuchet BattleForce 2 | +0.002 (+0.004, +0.001) | +0.020 | 0.02 | 87.80 | 1.6 | – | – | 22.2 |
| Trebuchet Grasslands N/S | +0.003 (+0.001, +0.004) | +0.024 | 0.03 | 80.95 | 2.7 | – | – | 30.8 |
| Preta Grasslands N/S | +0.004 (+0.009, −0.002) | +0.041 | 0.05 | 81.03 | 3.5 | – | – | 29.3 |
| Locust BattleForce 2 | +0.006 (−0.015, +0.026) | +0.059 | 0.03 | 77.00 | 1.5 | – | – | 28.6 |

- **S1 flags nothing**: the steepest falling draw share is UrbanMech Grasslands E/W's −0.018 / M, a tenth of Locust
  Desert's; 17 of 20 cells are within ±0.006. **S2 flags nothing**: the highest end draw share is UrbanMech Grasslands
  E/W's 0.14, below the validation's lowest gainer (0.21) and next to UrbanMech Grasslands N/S (0.16), which gained
  +2.2 at 6M. The greedy check agrees (every cell ≤ 9.7 % draws, the 15 % line nowhere near). Prediction (S1 nothing,
  S2 0–2, branch 2) **confirmed**.
- **Win slopes**: +0.015 to +0.059 / M, the same band as the six validation non-gainers (−0.007 to +0.076), and the
  budget entry showed the win slope does not rank the gain (ρ 0.10 there; −0.07 over the 10 validation cells here).
- **Not screened**: Downtown (its cells are an older sim's, `632bfc5`, held by BASELINES; not retrained) and Preta vs
  Hunchback (`cnn-hb-preta-reach-sb1202`, not a mirror cell, seeds 9501–9503).

## Conclusion

Branch 2 of the rule: **the screen supports no "6M on N named cells" file.** The 6M gains measured so far fall in two
groups: the four Desert Mountain 2 cells that ended 3M with a 20–33 % draw share (Locust, UrbanMech, Preta, Hunchback
Desert: ΔW +16.7 / +14.0 / +11.3 / +4.2, Δ(W − L) +14.4 / +7.9 / +14.4 / +3.6), and the six cells with few draws
(ΔW −0.2 to +3.3, mean +2.2). Every one of the four is already trained at 6M. Of the 20 cells without a 6M run none
looks like the first group: the largest training draw share at 3M's end is 0.14, the largest greedy draw share 9.7 %.
So the expected 6M gain on any of them is the second group's ≈ +2 win points, below the per-cell threshold T = 4.0 in
every single cell, at 12–40 lane-h each (≈ 515 lane-h for all 20).

On the predictor: the direction's draw slope does not survive validation (1 of 4 gainers, ρ −0.10 over 10 cells);
Locust Desert's falling draws were one instance of "a draw plateau at the end of 3M", not a curve shape that picks
cells. The draw *level* does split the 10 cells, but that rests on four Desert cells, is fitted after the fact,
confounded with the board, and partly arithmetic (draws to convert); it is a description of where 6M has paid, not
a tested predictor. It is no longer needed for the screen either way, since no unmeasured cell comes near it.

Hypothesis (S1 flags nothing, S2 0–2, branch 2): **confirmed** on the screen; the assignment's premise that the draw
slope is the predictor is **rejected**.

## Next steps

- No follow-up direction (branch 2). The budget question left for the user is the one already open in
  [budget 6M](2026-12-04-budget-6m.md): a recipe-wide 6M for ≈ +2 per non-Desert cell, or 6M values for the four Desert
  cells that already have them (Locust 77.6, UrbanMech 68.1, Preta 75.3, Hunchback 60.8; greedy two-seed means here).
- When a scoreboard is retrained (melee, firing control), rerun `budget_screen.py screen` on the new 3M runs: a cell
  whose end draw share is ≥ 0.20 is where 6M has paid every time so far (4 of 4).
