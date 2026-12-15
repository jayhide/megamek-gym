# Scoreboard round cap: what the cap-40 draws become when the same policies play on

> **Bottom line** — *Scoreboard round cap: cap-40 draws played on* · kind `diagnostic` · verdict `measured`
> **Q:** How many cap-40 draws per scoreboard cell are decided when the same policies play to 160 rounds, and what is left?
> **A:** Mostly not the cap: 54 % of cap draws are Desert standoffs, 2-8 % decided by round 80 (Princess parked out of sight 66 %). Mean gain +1.2 win points at cap 80; Locust Desert one seed +15.1.

Date: 2026-12-04 · Status: **concluded 2026-12-04** — the draws are mostly not the cap: 54 % of the 3,071 cap-40 draws
sit in four Desert Mountain 2 cells (+ a small Jenner BattleForce 2 one) where 2–8 % are decided by round 80 and the rest
is a no-contact standoff (Princess parked out of sight 66 % of what no cap ends, evasion 24 %, a disarmed in-sight
standoff 10 %); the Preta open-board cells are the cap (91–94 % decided) but outcome-neutral (W ≈ L); Locust Desert 9401
(+15.1 win points) and UrbanMech Grasslands (+4.7 / +3.2) are where a cap-80 reading moves the score ("Conclusion").
Design committed (`850b5af`) before any quoted game.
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

Workstation, 2026-12-04 00:22–01:25 PST, no JVM, 6 processes, one torch thread each, clean worktree at `850b5af` (this
entry's design commit; sim `39f3d84`), compiled pathfinder built for it (`tools/build_pathfind.py --build-lib`,
fingerprint `82d9db2d1d6c7169`; `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`), main checkout's venv interpreter. Every number
below is **measured here** unless marked carried over.

- **Run 1**: 63 checkpoints × seeds 1–1000, cap 160, `train` (50 min wall). **Run 0** (gate): 63 × seeds 1–100, cap 40.
  **Run 2**: the 3,071 run-1 cap-40 draws (61 checkpoints; two had none) to 160 under `clamp` (12 min).
- **Gate: passed.** 6,300 run-0 games equal their run-1 games over rounds 1–40 (every round-series field) and in
  outcome and length where they ended by 40; 3,071 run-2 games equal their run-1 games over rounds 1–40: 0 mismatches.
- Sample check: the per-seed games' cap-40 win % per cell is within 2.4 points of the eval records' (carried over,
  2 × 1000 chained games) in 30 of 31 cells (mean |Δ| 1.0); Preta Desert −3.4; draws within 1.0 everywhere.
- Records (gitignored, workstation): `runs/analysis/cap80_1204/` — `rec/run{0,1,2}_<run>_<seed>.json.gz`
  (`weapon_loss.py run --out`), `seeds/` (run-2 seed lists), `analyze.py` (gate, tables, classes, rule), `final.txt`
  (its output: every seed and pool row), `per_run.json`, `sidle.py` (armament of the draws left at 160), `job.sh`,
  `jobs*.txt`. Re-read: `REC=runs/analysis/cap80_1204/rec python3 runs/analysis/cap80_1204/analyze.py`.

## Results

### Cells with ≥ 20 cap-40 draws (pooled; per seed after the `/`)

Cap draws = % of the cell's games; "by 80" = share of them decided (W / L) by round 80 under `train`; `clamp` by 80;
"left at 160" with its class over rounds 151–160 (in brackets: games with no line of sight in the whole game); win %
over all the cell's games at cap 40 → 80 (Δ80), loss % likewise.

| Cell | cap draws | by 80 (W / L) | `clamp` by 80 | by 160: W / L / left | left at 160: class | W 40 → 80 (Δ80) | L 40 → 80 | verdict |
|---|---|---|---|---|---|---|---|---|
| UrbanMech Desert | 647 (32.4 %) / 340, 307 | **2 %** (11 / 3) / 2, 3 % | 2 % | 17 / 4 / 626 | P 551, S-idle 44, E 31 (414) | 52.4 → 52.9 (+0.6) / +0.5, +0.6 | 13.4 → 13.6 | **standoff (P)** |
| Hunchback Desert | 541 (27.1 %) / 273, 268 | **6 %** (26 / 9) / 8, 5 % | 8 % | 41 / 15 / 485 | P 356, E 129 (369) | 56.2 → 57.5 (+1.3) / +1.5, +1.1 | 14.5 → 14.9 | **standoff (P)** |
| Preta Desert | 410 (20.5 %) / 217, 193 | **8 %** (22 / 11) / 7, 9 % | 7 % | 36 / 30 / 343 | P 190, E 152, S-fight 1 (7) | 60.6 → 61.8 (+1.1) / +1.2, +1.0 | 17.8 → 18.4 | **standoff (mixed P / E)** |
| Treb Desert | 48 (2.4 %) / 33, 15 | **4 %** (1 / 1) / 0, 13 % | 4 % | 1 / 1 / 46 | P 26, E 20 (16) | 75.8 → 75.9 (+0.1) | 17.1 → 17.1 | **standoff (mixed)** (9402: few) |
| Jenner BattleForce 2 | 25 (1.2 %) / 10, 15 | **28 %** (2 / 5) / 10, 40 % | 28 % | 2 / 5 / 18 | E 9, P 6, S-idle 3 | 71.3 → 71.4 (+0.1) | 26.6 → 26.9 | **standoff (mixed)** (both seeds few) |
| Locust Desert | 406 (20.3 %) / **358, 48** | **53 %** (178 / 36) / **50, 71 %** | 52 % | 190 / 41 / 175 | E 132, P 33, S-idle 10 (51) | 60.1 → 69.0 (**+8.9**) / **+15.1, +2.7** | 19.3 → 21.1 | **partial (rest E)**; **seed-split**: 9401 partial, 9402 cap (costs wins) |
| UrbanMech Woodland | 88 (4.4 %) / 43, 45 | **49 %** (19 / 24) / 51, 47 % | 47 % | 26 / 25 / 37 | S-idle 25, P 12 | 77.5 → 78.5 (+0.9) | 17.4 → 18.6 | **partial (rest S-idle)** |
| UrbanMech BattleForce 2 | 44 (2.2 %) / 20, 24 | **57 %** (18 / 7) / 55, 58 % | 57 % | 24 / 7 / 13 | S-idle 12, P 1 | 79.0 → 79.8 (+0.9) | 18.4 → 18.8 | **partial (rest S-idle)** |
| UrbanMech Grasslands N/S | 241 (12.1 %) / 115, 126 | **61 %** (94 / 54) / 65, 58 % | 61 % | 101 / 69 / 71 | S-idle 42, P 27, S-fight 2 | 68.8 → 73.5 (**+4.7**) / +5.0, +4.4 | 18.5 → 21.2 | **cap (mixed outcome)**; seed-split near the line: 9401 cap (costs wins), 9402 partial |
| UrbanMech Grasslands E/W | 180 (9.0 %) / 93, 87 | **60 %** (65 / 43) / 63, 56 % | 61 % | 76 / 48 / 56 | S-idle 40, P 10, S-fight 6 | 72.5 → 75.8 (**+3.2**) / +3.8, +2.7 | 18.1 → 20.2 | **cap (mixed outcome)**; seed-split near the line: 9401 cap, 9402 partial |
| Hunchback BattleForce 2 | 21 (1.1 %) / 5, 16 | **71 %** (9 / 6) | 71 % | 9 / 6 / 6 | P 4, S-idle 2 | 80.2 → 80.7 (+0.5) | 16.9 → 17.2 | **cap (mixed outcome)** (both seeds few) |
| Locust BattleForce 2 | 31 (1.6 %) / 12, 19 | **87 %** (17 / 10) | 87 % | 19 / 10 / 2 | P 2 | 76.1 → 77.0 (+0.8) | 22.1 → 22.6 | **cap (mixed outcome)** (both seeds few) |
| Preta Grasslands N/S | 68 (3.4 %) / 30, 38 | **94 %** (34 / 30) / 93, 95 % | 94 % | 34 / 31 / 3 | P 3 | 82.5 → 84.2 (+1.7) / +1.5, +1.9 | 14.0 → 15.5 | **cap (mixed outcome)** |
| Preta Grasslands E/W | 81 (4.0 %) / 36, 45 | **91 %** (42 / 31) / 92, 91 % | 94 % | 45 / 33 / 2 | P 2 | 81.0 → 83.2 (+2.1) / +1.6, +2.6 | 14.8 → 16.4 | **cap (mixed outcome)** |
| Preta Woodland | 97 (4.8 %) / 57, 40 | **93 %** (44 / 46) / 89, 98 % | 94 % | 49 / 47 / 1 | P 1 | 81.3 → 83.5 (+2.2) / +2.2, +2.2 | 13.8 → 16.1 | **cap (mixed outcome)** |

Median end round of the decided cap draws: 41–68 in every *cap* / *partial* cell (Preta Woodland 54, UrbanMech Grasslands
52, Locust Desert 49), 62–83 in the *standoff* cells.

### Cells with < 20 cap-40 draws ("few"; pooled cap draws, decided by 80, Δ80)

Hunchback vs Preta (reverse) 7, 57 %, +0.1; Hunchback Woodland 9, 33 %, +0.1; Grasslands N/S 4, +0.1; E/W 0; Jenner
Woodland 13, 8 %, +0.1; Desert 12, 58 %, +0.2; Grasslands N/S 9, +0.1; E/W 11, +0.1; Locust Woodland 5, +0.1;
Grasslands N/S 12, 92 %, +0.4; E/W 18, 100 %, +0.5; Preta BattleForce 2 17, 82 %, +0.3; Trebuchet Woodland 6, +0.1;
Grasslands N/S 11, +0.1; E/W 4, 0.0; BattleForce 2 5, +0.1. In all 16, cap-40 draws are ≤ 0.9 % of games and Δ80 ≤ +0.5.

### Across the scoreboard

- **Cap draws by verdict** (3,071 over 31 cells, 63,000 games): standoff cells 1,671 (54 %), cap cells 719 (23 %),
  partial 538 (18 %), few 143 (5 %).
- **The class at the cap predicts the played-on outcome** (all cells, the open-board entry's classes over rounds 31–40):
  **S-fight** (in sight, damage dealt) 757 / 833 = **91 %** decided by 80; **S-idle** (in sight, no damage) 69 / 283 =
  24 %; **E** 60 / 680 = 9 %; **P** 84 / 1,275 = **7 %**.
- **What no cap ends** (1,948 left at 160): **P 1,276 (66 %)**, E 473 (24 %), S-idle 190 (10 %), S-fight 9. Of them, 857
  never had line of sight in the whole game (UrbanMech Desert 414, Hunchback Desert 369).
- **S-idle at 160 is a disarmed standoff**: in the UrbanMech Grasslands / Woodland cells (`sidle.py`), 39 of 107 have
  only the Small Laser left on both sides (AC/10 dry or destroyed) and stand 4+ hexes apart (its range is 3); 24 have no
  usable weapon on either side at range ≤ 3 (4 more farther apart); the rest have one side disarmed.
- **Δ80** (win points, cap 80 − cap 40, over all games): mean over the 24 open-board mirror cells **+1.19**, BattleForce
  2 cells +0.44; ≥ 3 in Locust Desert (+8.9; 9401 +15.1), UrbanMech Grasslands N/S (+4.7) and E/W (+3.2). Losses rise
  with wins: in the Preta mirror cells the extra decided games split about evenly (W / L of the decided by 80: 44 / 46,
  34 / 30, 42 / 31), so the net W − L change is −0.1 / +0.2 / +0.6 points; UrbanMech Grasslands +2.0 / +1.2, Locust
  Desert +7.1.
- **`train` vs `clamp`**: decided by 80 within 3 points in every cell with a verdict (largest: Preta Grasslands E/W 91
  vs 94, Locust Desert 53 vs 52).

### Rule

Per cell: **standoff** — UrbanMech Desert (P), Hunchback Desert (P), Preta Desert (mixed P / E), Trebuchet Desert (mixed;
9402 few), Jenner BattleForce 2 (mixed; small); **partial** — Locust Desert (rest E; **seed-split**: 9401 partial at 50 %,
9402 cap), UrbanMech Woodland and BattleForce 2 (rest S-idle); **cap** — UrbanMech Grasslands N/S and E/W (61 / 60 %,
at the line, each seed-split cap / partial), Preta Grasslands N/S, E/W and Woodland (91–94 %), Hunchback and Locust
BattleForce 2 (small); every *cap* cell with **mixed outcome** (no cell's decided games are ≥ 2/3 wins pooled; UrbanMech
Grasslands N/S 9401 and Locust Desert 9402 are, per seed); 16 cells **few**. No verdict bounded by the round feature.

Scoreboard reading: three cells with Δ80 ≥ 3 and a 24-cell mean of +1.19 ≥ 1 → **the rule's branch is "recommend a
cap-80 reading beside cap 40"**. The standoff cells hold 54 % of the cap draws: for them the cap is not the lever.

### Predictions

| Prediction | Measured | |
|---|---|---|
| 1. UrbanMech / Hunchback Desert standoff, mode P | 2 % / 6 % decided; P 88 % / 73 % of what is left | confirmed |
| 2. Preta Desert partial or standoff, mixed / P | standoff, P 190 / E 152 | confirmed |
| 2. Locust Desert seed-split: 9401 standoff (E), 9402 few or cap | 9401 **partial** (50 %, mostly wins), rest E; 9402 cap | half: 9401 is not a standoff |
| 3. Trebuchet Desert partial | standoff (4 %) | missed |
| 4. Other ≥ 20-draw cells cap, costing wins | branch cap for Preta / BattleForce 2 / UrbanMech Grasslands; **outcome mixed**, not wins; UrbanMech Woodland / BattleForce 2 partial, Jenner BattleForce 2 standoff | branch mostly confirmed, "costs wins" missed |
| 4. UrbanMech Grasslands partial | cap, at the line (61 / 60 %), seeds split | missed narrowly |
| 5. Most ≈ 1–3 % cells few | 16 of 31 few; the BattleForce 2 Hunchback / Jenner / Locust cells cross 20 pooled | confirmed |
| 6. > 50 % of cap draws in standoff cells | 54 % | confirmed |
| 7. Mean Δ80 +0.5 to +2.5 | +1.19 | confirmed |
| 7. No Desert cell above +5 | Locust Desert +8.9 | missed |
| 8. `train` vs `clamp` within 10 points | ≤ 3 everywhere | confirmed |
| 9. > 60 % of what is left at 160 is P | 66 % | confirmed |

## Conclusion

**The scoreboard's draws are mostly not the cap.** Of the 3,071 cap-40 draws in 63,000 per-seed greedy games, 54 % sit in
five *standoff* cells where almost nothing is decided by round 160 — the Desert Mountain 2 cells of the UrbanMech (2 %
decided by 80), Hunchback (6 %), Preta (8 %) and Trebuchet (4 %), plus a small Jenner BattleForce 2 cell. What no cap
ends is two thirds **P** (Princess parked out of sight, the open-board entry's (4,3) ridge stand: 857 of the games left
at 160 never had line of sight at all), a quarter **E** (out of sight, Princess moving: Preta and Locust Desert) and a
tenth **S-idle**, a disarmed standoff in sight (the UrbanMech pair with their AC/10s dry or destroyed, Small Lasers only,
standing outside their 3-hex range). The class a draw has at round 40 tells which it is: a draw still exchanging fire at
the cap (S-fight) is decided by round 80 nine times in ten; a P / E draw less than one time in ten. Holding the round
feature at its training maximum changes nothing (≤ 3 points).

**Where the cap is the reason, it does not mostly hide wins on the mirrors.** The Preta mirror cells (Woodland,
Grasslands N/S and E/W) are the Preta vs Hunchback picture in mechanism (91–94 % decided by 80, after an exchange) but not
in outcome: the extra games split about evenly between wins and losses (net W − L −0.1 to +0.6), unlike the forward
pairing's nine in ten wins (carried over). The UrbanMech Grasslands cells are at the 60 % line (half decided, the rest
a disarmed standoff) and gain +4.7 / +3.2 win points (+2.0 / +1.2 net). The one large exception is **Locust Desert
9401**: half its 358 cap draws are decided by 80, 151 wins to 29 losses, +15.1 win points — the seed-sensitive cell's low
seed draws are, in half the games, a slow win the cap cuts off, the rest out-of-sight evasion (E). Its 9402 seed has 48
cap draws, 71 % decided.

For the scoreboard review, per cell: **Desert (UrbanMech, Hunchback, Preta, Trebuchet): a no-contact standoff** — the
draw share is Princess parked behind the ridge (and for the Preta also an evasion standoff), not the cap; a longer cap or
cap-80 column leaves it unchanged (Δ80 ≤ +1.3). **Locust Desert: half cap, half standoff, seed-dependent.** **UrbanMech
open boards: half cap, half a disarmed standoff.** **Preta open boards: the cap, outcome-neutral.** **All other cells:
draws ≤ 0.9 %, nothing to read.** By the pre-registered rule the recommendation is a cap-80 reading beside cap 40
(eval-only, `--round-feature train`), but its effect is concentrated in three cells (Locust Desert, UrbanMech Grasslands
×2) and moves every other cell by ≤ 2.2 win points with losses rising alongside; the larger draw share (Desert) needs a
different answer than the cap (the row "Desert Mountain 2 ridge stand at (4,3): Java check" first). The cap / recipe
decision is the user's.

Caveat: these are policies trained at cap 40, played on; a policy trained with a longer cap could play the early game
differently (draw penalty, round feature). The per-seed games are a different sample of the same policies than the
eval records (cap-40 win % within 1.0 points on average).

## Next steps

Proposed as BACKLOG rows (not started):

- **UrbanMech disarmed standoff (S-idle)**: in the UrbanMech open-board cells 59–71 % of the draws that no cap
  ends are both units in sight with nothing that reaches (Small Lasers only at 4+ hexes) or nothing left at all at range
  ≤ 3, for 120 rounds. Who keeps the distance (the agent, Princess, both), and would an agent kick (melee, Future Goal 1)
  end the adjacent disarmed games? Viewer replays of the S-idle seeds in `runs/analysis/cap80_1204/rec/run1_*urbie-grass*`
  (`sidle.py` lists them); eval-only, workstation, ~1 h. Relevant to the melee step's evaluation (a melee-capable agent
  should end these).
- **Locust Desert 9401** (no new row; input to the existing row "Locust Desert bimodality"): half its 358 cap draws are
  wins by round 80 (151 W / 29 L; S-fight at the cap, 92 % decided), the rest out-of-sight evasion (E) that no cap ends —
  so the low mode is half a slow win cut off by the cap, half a standoff. Seeds in
  `runs/analysis/cap80_1204/rec/run1_cnn-mir-locust-desert-sb1202_9401.json.gz`.
