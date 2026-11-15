# Multi-board training (board pool, per-env assignment)

Date: 2026-11-14 · Status: in-progress (dispatched 2026-11-15 07:02 UTC)
Git: megamek-gym `2ce0b48` (+ this entry's commit), megamek `984a23338e`

## Hypothesis

The cross-board transfer eval ([2026-11-14](2026-11-14-cross-board-transfer.md)) showed the reach-on
recipe learns the board it trains on: own-board mean 69.6 vs 47.3 off-board, and the best single
survey checkpoint per unit is 9–17 points below the per-board specialists on the same boards. The
architecture is not the limit (board size transfers for free), the training distribution is.

**Claim:** training one policy over a pool of boards closes most of that gap at the *same* total
step budget — the boards share most of what has to be learned (range, facing, cover, the opponent),
so 3M steps split over four boards should cost a few points per board against a specialist that had
3M on one, not the 9–17 a single-board policy loses.

**Predicted outcome** (3M steps, pool of the four 16×17 boards): in-pool mean about 5–6 below the
specialists for the Trebuchet (≈ 68 vs 73.6) and about 8 below for the Locust (≈ 72 vs 80.5), with
Downtown the weakest cell for both; Grasslands (held out, never trained on) at 70–75, above every
single-board transfer into it. The 6M arm adds 2–3 points in-pool. The Hunchback is the unit I am
least sure of (Downtown and Desert are standoff boards for it; it may learn to wait everywhere).

**Decision rule** (greedy win %, 2 × 1000 deterministic episodes per board, written before any run).
Per unit, let S = the specialists' mean over the four pool boards, B = the best single survey
checkpoint's mean over the same four boards, and M = the multi-board policy's mean over them:

| Unit | S (specialists) | B (best single: source) | Gap S − B | Confirm if M ≥ | Grasslands: specialist / best transfer from a pool board |
|---|---|---|---|---|---|
| Trebuchet TBT-5S | 73.6 | 64.2 (Desert Mtn 2) | 9.4 | 68.9 | 82.2 / 69.0 |
| Locust LCT-1V | 80.5 | 63.4 (Desert Mtn 2) | 17.1 | 72.0 | 81.5 / 70.1 |
| Hunchback HBK-4G | 65.7 | 53.1 (BattleForce 2) | 12.6 | 59.4 | 73.5 / 62.3 |

- **Confirmed**: M recovers at least half the gap (the "Confirm if" column) for the Trebuchet *and*
  the Locust, on both 3M seeds of each. Then `board_pool` is proposed as the recipe for the next
  BASELINES column (the default change itself is the user's decision).
- **Rejected**: M ≤ B + 2 for either unit on both seeds — one policy over four boards is no better
  than the best specialist used everywhere; the next step is capacity / budget, not the distribution.
- **Inconclusive**: in between, or the two seeds of a unit split. The 6M arm then says whether it is
  budget (6M ≥ the bar ⇒ rerun the recipe at a per-board-matched budget) or not.
- **Held-out board** (reported separately, does not gate the verdict): Grasslands ≥ the best
  single-board transfer into it means the pool generalizes beyond itself; below the *worst* flat-board
  transfer (Trebuchet 62.6, Locust 67.1) would mean the pool policy memorizes four boards.
- Seeds are reported individually; per-board cells too, since a mean can hide one collapsed board
  (Downtown).

## Setup

- **Code** (this commit): `board_pool: [boards]` in `MegaMekConfig` — env *i* of the training vector
  env plays `board_pool[i % len]` for the whole run (`board_for_env`, applied in
  `train_ppo.make_env`; the env sees a plain single-board config). All pool boards must share
  `board`'s dimensions, because the envs share one observation shape; that is why Grasslands 32×17
  is outside the pool and serves as the held-out board. Per-env rather than per-episode sampling is
  the minimal form: no change inside `Game`, and each rollout is an equal *step* share of the boards
  (38 envs → 10 / 10 / 9 / 9). Per-board training curves: `boards/<name>/rolling_win_pct`,
  `rolling_draw_pct`. Tests: `tests/test_board_pool.py`; local smoke (8 envs, 8k steps) trained on
  all four boards and its checkpoint evaluated on Grasslands.
- **Configs**: `configs/multiboard/` — each a copy of `configs/mirror_survey/<unit>_woodland.yaml`
  with `board_pool` = Woodland, Desert Mountain 2, BattleForce 2, City (Downtown), a new `exp_name`
  and, where noted, seed / `total_timesteps`. Nothing else changes (reach on, 38 envs, N/S zones,
  40 rounds).
- **Baselines** (by name): the 2026-11-12 survey runs `cnn-mir-<unit>-<board>-reach__9401__*`
  (own-board cells in [BASELINES.md](BASELINES.md), off-board cells in the transfer entry).

| Arm | Runs | Steps | What it decides |
|---|---|---|---|
| pool4, 3M — **decisive** | Trebuchet × seeds 9401, 9402; Locust × seeds 9401, 9402 | 3M (~6 h) | the verdict above: is a generalist nearly free at a matched budget? |
| pool4, 3M, third unit | Hunchback × seed 9401 | 3M | whether the result holds for the worst-transferring slow brawler (single seed: indicative only) |
| pool4, 6M — budget arm | Trebuchet, Locust × seed 9401 | 6M (~12 h) | separates "needs more steps" from "does not work" if the 3M arm is inconclusive; otherwise the size of the budget effect |
| rider: Preta / Downtown seed 9402 | `configs/multiboard/preta_downtown_s9402.yaml` (survey config, seed only) | 3M | BACKLOG row: is the 9.6 % (85 % draws) Downtown cell a collapsed seed? ≥ 27.8 (the Woodland policy's score there) ⇒ yes, the scoreboard cell changes; ≤ 15 with ≥ 70 % draws ⇒ the standoff is where training lands on this pairing |

- **Evals**: every multi-board checkpoint on all five survey boards with the target board's survey
  config (`eval.py --config configs/mirror_survey/<unit>_<board>.yaml`, 2 × 1000 deterministic
  episodes, seeds 1 and 2), chained with `after:` — 70 evals; the Preta run gets the standard two.
- **Queue**: `configs/queue_multiboard.yaml`, 8 training runs + 72 evals, 6M runs first. Eight lanes
  are full for ~6 h, then two lanes train while the 3M runs' evals drain; ~12–13 h end to end.

## Runs

<!-- dated progress lines from the watcher; table at close-out -->

- 2026-11-15 07:02 UTC — approved as written and dispatched as inbox file `95-multiboard.yaml`,
  queue `runs/queue__20261115_070239` (8 lanes): the two 6M runs, the five 3M multi-board runs and
  the Preta / Downtown rider all started together.
- 2026-11-15 12:29 UTC — `cnn-mb-hbk-pool4__9401` finished (5h26, 152 SPS, train win 57.4 %, rolling 70.0 %); its ten evals started.
- 2026-11-15 13:06 UTC — rider `cnn-mir-preta-downtown-reach__9402` finished (6h03, 137 SPS, train win 13.2 %, rolling 22.0 %).
- 2026-11-15 13:54–13:56 UTC — `cnn-mb-treb-pool4__9401` (6h51, 121 SPS, train win 59.6 %, rolling 72.0 %) and `cnn-mb-treb-pool4__9402` (6h53, 120 SPS, train win 60.3 %, rolling 72.0 %) finished.
- 2026-11-15 17:02–17:08 UTC — `cnn-mb-locust-pool4__9401` (10h11, 81 SPS, train win 55.3 %, rolling 66.0 %) and `cnn-mb-locust-pool4__9402` (10h12, 81 SPS, train win 55.5 %, rolling 76.0 %) finished.
- 2026-11-15 19:35 UTC — `cnn-mb-treb-pool4-6m__9401` finished (12h32, 132 SPS, train win 63.6 %, rolling 76.0 %).
- 2026-11-15 23:00 UTC — `cnn-mb-locust-pool4-6m__9401` finished (15h57, 104 SPS, train win 64.6 %, rolling 68.0 %); last training run of the queue.

## Results

## Conclusion

## Next steps
