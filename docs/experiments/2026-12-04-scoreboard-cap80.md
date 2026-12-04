# Scoreboard round cap: what the cap-40 draws become when the same policies play on

Date: 2026-12-04 · Status: **design committed before any quoted game**
Git: megamek-gym: entry committed before any quoted game; games played in a clean worktree at that commit (sim = last
commit under `megamek_gym/`: `39f3d84`, the `sb1202` / `sb1130` runs' own sim; master `97aaf3b` merged a sim API whose
default leaves games identical by hash). megamek unchanged (no JVM). Eval-only, workstation, ≤ 6 processes; no training.

## Question

BACKLOG row "Round cap of the scoreboard (cap-80 reading)". On Preta vs Hunchback 61–73 % of the cap-40 draws are
decided by round 80 when the same policies play on, nine in ten as wins
([2026-12-03-preta-arm-loss-and-cap.md](2026-12-03-preta-arm-loss-and-cap.md), carried over). Across the current
scoreboard — per cell — how many cap-40 draws are decided if play goes on, how do they end, and what is left that no
cap ends? The scoreboard review needs to know, per cell, whether the draw share is the cap, a no-contact standoff, or
something else. Nothing here assumes the Preta result generalises.

Already known (carried over, [2026-12-02-open-board-retrain-1202.md](2026-12-02-open-board-retrain-1202.md) "Desert
Mountain 2 draw replays", 200 games × 12 Desert checkpoints, seeds 1000–1199): the slow units' Desert draws are Princess
parked at (4,3) behind the ridge with the agent at the north edge (class **P**); Preta Desert mixed P / E; Locust Desert
9401 mostly **E**. That is the classification *at the cap*; this entry is the **played-on** reading and does not repeat it.

## Design

**Checkpoints** (`runs/<run>/checkpoints/latest.pt`, all local): the 48 open-board mirror runs `cnn-mir-*-sb1202__{9401,9402}`
(six units × Woodland, Desert Mountain 2, Grasslands N/S, Grasslands E/W), the reverse cell
`cnn-hb-preta-reach-sb1202__{9501,9502,9503}`, and the 12 BattleForce 2 runs `cnn-mir-*-bf2-sb1130__{9401,9402}`:
**63 checkpoints, 31 cells.** Preta vs Hunchback (`pr1201`) is not replayed (carried over).

**Instrument**: `tools/analysis/weapon_loss.py run` (unchanged; per-seed games, the seeding of
`mirror_draw_diagnosis.py`), own config from the checkpoint.

- **Run 1**: every checkpoint, env seeds 1–1000, `--cap 160 --round-feature train` (the observation's round feature
  stays `round / 40`, so up to round 40 the observation is the checkpoint's own; past 40 it exceeds 1.0).
- **Run 2 (round-feature bound)**: the run-1 cap-40 draw seeds of every checkpoint again to 160 with
  `--round-feature clamp` (held at 1.0 past 40).
- **Gate before any reading**: run 0 = seeds 1–100 of every checkpoint at its own cap (`--cap 40`, the checkpoint's own
  games); every run-1 game of those seeds must equal its run-0 game over rounds 1–40 (round series: all fields) and in
  outcome and length where it ended by round 40; every run-2 game must equal its run-1 game over rounds 1–40. A mismatch
  stops the reading.

The 1,000 per-seed games are not the eval records' games (`eval.py` chains one seed through 1,000 resets); their cap-40
W / L / D are reported beside the eval records' (carried over) as a sample check.

### Measures

A **cap-40 draw** = a run-1 game longer than 40 rounds, or a draw at round 40 (`weapon_loss.outcome_at`). Draws before
round 40 (both units destroyed) are counted apart and are not cap draws.

Per cell (pooled over its seeds; every seed reported): cap-40 draws (n, % of games); of them W / L / still drawn at caps
60, 80, 120, 160 under `train`; decided by 80 and 160 under `clamp`; median end round of the decided; whole-cell W / L / D
at caps 40 and 80 and the **win-point gain Δ80 = W(80) − W(40)**.

**Classes** (the open-board entry's, over a window of 10 rounds, from the round series; `los_w` = share of rounds in
which either unit sees the other as they stand to fire; `opp_still_w` = share of rounds Princess's unit ended in the hex it
began in): **P** `los_w ≤ 0.2` and `opp_still_w ≥ 0.8`; **E** `los_w ≤ 0.2`, `opp_still_w < 0.8`; **S** `los_w > 0.2`, split
into **S-fight** (either side dealt weapon or physical damage in the window) and **S-idle** (none). Applied to every
cap-40 draw over rounds 31–40 (its class *at the cap*) and to every game still drawn at 160 over rounds 151–160 (*what no
cap ends*). Cross-tab: decided by 80 / 160 per class at the cap.

## Decision rule (per cell, `train`, pooled over the cell's seeds)

- Fewer than **20** cap-40 draws → **few** (numbers reported, no verdict).
- Decided by 80 **≥ 60 %** → **cap**; with W ≥ 2/3 of the decided → "the cap costs wins", L ≥ 2/3 → "the cap hides
  losses", else mixed outcome.
- Decided by 80 **≤ 30 %** → **standoff, not the cap**; its mode = the class of the draws still standing at 160 with
  ≥ 60 % of them (P / E / S-fight / S-idle), else mixed (shares reported).
- Between → **partial**, with the class of what remains at 160.
- `train` vs `clamp` decided-by-80 differ by > 10 points → the verdict is reported as the range and marked **bounded by
  the round feature**.
- A cell whose two seeds land in different branches is reported per seed and marked **seed-split** (Locust Desert is
  seed-sensitive on this recipe).

**Scoreboard reading (for the review; the recommendation is the user's decision):**
- cap draws pooled over all cells: the share sitting in *standoff* cells vs *cap* cells;
- if any cell has Δ80 ≥ 3 win points, or the mean Δ80 over the 24 mirror cells is ≥ 1 point → recommend a cap-80
  reading beside cap 40 in the scoreboard (eval-only, `--round-feature train`); otherwise the cap-40 column stands as is;
- *standoff* cells: the cap is not the lever; their draw share is named by its class as the review's question.

## Predictions (before any quoted game)

A 30-game smoke of the tool on two Desert checkpoints (UrbanMech and Locust 9401, seeds 1–30, the worktree below,
timing only, not quoted) showed 11 and 9 of 30 games still drawn at round 160 before these were written.

1. UrbanMech Desert and Hunchback Desert: **standoff**, mode **P** (70 %).
2. Preta Desert: partial or standoff, mixed / P (50 %); Locust Desert **seed-split**: 9401 standoff (E), 9402 few or
   cap (55 %).
3. Trebuchet Desert (≈ 6 % draws): partial (40 %).
4. The open-board cells with ≥ 20 cap draws outside Desert (Woodland / Grasslands Preta and UrbanMech, BattleForce 2 where
   enough): **cap**, the cap costs wins (60 %); UrbanMech Grasslands N/S and E/W (≈ 10 % draws) partial (40 %).
5. Most other cells (≈ 1–3 % draws): **few** (80 %).
6. Of all cap-40 draws pooled over the 31 cells, > 50 % lie in *standoff* cells (70 %).
7. Mean Δ80 over the 24 mirror cells between +0.5 and +2.5 points (60 %); no Desert cell above +5 (60 %).
8. `train` vs `clamp` within 10 points in every cell with a verdict (70 %).
9. What remains at 160 over all cells: > 60 % P (60 %).

## Runs

## Results

## Conclusion

## Next steps
