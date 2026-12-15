# Budget screen: which scoreboard cells would a 6M budget help?

> **Bottom line** — *Budget screen: which cells would 6M help* · kind `diagnostic` · verdict `in-progress`
> **Q:** Does an end-of-training curve statistic of the 3M scoreboard runs predict which cells gain from 6M, and which cells without a 6M run does it flag?
> **A:** Running.

Date: 2026-12-14 · Status: in-progress (validation measured, decision rule committed before the screen)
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

## Screen

(Filled after the rule's commit.)
