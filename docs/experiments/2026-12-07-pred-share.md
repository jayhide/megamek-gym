# Predictor shared across pairings: frozen pred policies on another cell's predictor

> **Bottom line** — *Predictor shared across pairings* · kind `diagnostic` · verdict `measured`
> **Q:** How much of a frozen predicted-reply policy's performance depends on its own pairing's predictor?
> **A:** Little: another pairing's predictor keeps 0.86-0.96 of the gain over reach, a no-information predictor 0.86-0.89. The own predictor is worth about +1.7 win points; an other-board one can cost more than none.

Date: 2026-12-07 · Status: **concluded 2026-12-07 — "transfers" (Q_same 0.89 / 0.95), but the null control keeps 0.86 / 0.89**: the predictor is worth ~1.7 win points to a frozen pred policy (+1.5 to +1.9 per cell), a same-board foreign one keeps most of that; the pred column's +13 / +15 on Preta / Hunchback Desert is mostly not carried by the predicted hex
Git: megamek-gym branch `pred-share` off master `1454e6f` (eval-side plumbing + tool + this entry; no change to the
observation, the agent, the trainer or the sim); megamek unchanged (no Java). Workstation, sim only, clean worktree,
compiled pathfinder built for the worktree (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`).

## Question

BACKLOG row "Predictor shared across pairings of one board". A `predicted_reply_channels` column costs every cell a
~6 h predictor (an `aux_enemy_coef` run) trained on that pairing ([round two](2026-12-06-oracle-gap-round-two.md),
"Cost"): the main cost objection to making the block the recipe (an open user decision). **How much of a frozen
pred policy's performance depends on its own pairing's predictor?** Eval-only: each of the ten file-97 pred
checkpoints (round two, `cnn-mir-<cell>-pred-og1206__940{1,2}`) played greedy with (a) its own predictor, (b) a
predictor trained for another pairing on the same board, (c) one trained on the other board, plus controls; and
each predictor's top-1 on each foreign pairing.

What it changes: whether a shared / pooled predictor (one per board, or one overall) is worth a training experiment,
and how the per-pairing cost is described to the user.

**Limit (stated before the result):** a frozen policy swapped onto a foreign predictor is a **lower bound** on what a
policy *trained* with a shared predictor would do: the policy learned its own predictor's errors (where it is wrong,
and how far to trust it), and a foreign predictor's errors are new to it. A small loss here says a shared predictor
is safe; a large loss does not say a trained-with-shared policy would lose as much.

Design rule (CLAUDE.md "Project Goal"): the predictor is learned from play (opponent-agnostic); `oraclehex`
(`predicted_reply_oracle_hex`) below is an eval-only diagnostic of Princess's actual reply, never a feature.

## Cells, policies, predictors

All five cells of round two (16×17 boards: Desert Mountain 2 and Woodland share the observation layout, so every
predictor fits every policy's layout; checked by `ReplyPredictor` at load).

| Cell | Pred policies (seeds 9401 / 9402) | Own predictor (sha256) | reach `sb1202` win % (carried over) | own pred win % (round two, carried over) |
|---|---|---|---|---|
| treb-desert | `cnn-mir-treb-desert-pred-og1206__940{1,2}` | `cnn-mir-treb-desert-auxc05-og1206__9401` (`e6a0fba5…`) | 75.55 | 78.75 |
| preta-desert | `cnn-mir-preta-desert-pred-og1206__940{1,2}` | `cnn-mir-preta-desert-auxc05-og1206__9401` (`b40e9632…`) | 64.025 | 77.15 |
| hbk-desert | `cnn-mir-hbk-desert-pred-og1206__940{1,2}` | `cnn-mir-hbk-desert-auxc05-og1206__9401` (`28eb5b34…`) | 56.65 | 72.025 |
| jenner-woodland | `cnn-mir-jenner-woodland-pred-og1206__940{1,2}` | `cnn-mir-jenner-woodland-auxc05-og1206__9401` (`5a5239bb…`) | 77.325 | 79.525 |
| preta-woodland | `cnn-mir-preta-woodland-pred-og1206__940{1,2}` | `cnn-mir-preta-woodland-auxc05-og1206__9401` (`ad62d9ad…`) | 80.95 | 83.375 |

The predictors are the predictor runs' `checkpoints/latest.pt` (sha256 equal to the queue-dir copies the pred runs
trained on, checked).

## Arms

Every policy × every arm, eval seeds 1 and 2, 1,000 greedy games each (`eval.py --deterministic`, the checkpoint's
own config otherwise; the arm only replaces the predictor):

| Arm | What | Per policy |
|---|---|---|
| **own** | its own predictor, named with `--predictor` (same file: must play the unswapped games) | 1 |
| **same-board** | each other cell's predictor on its board (Desert policies: 2; Woodland policies: 1) | 1–2 |
| **other-board** | each predictor of the other board (Desert policies: 2 Woodland predictors; Woodland policies: 3 Desert) | 2–3 |
| **null** (control) | no information: a copy of a predictor with the head's output layer zeroed (`pred_share.py null`; sha256 `206cb515…`), so every hex of the enemy's reachable set ties and the block's hex is the set's lowest flat index (north-most row, then west-most column) other than the candidate: a fixed guess that reads nothing | 1 |
| **oraclehex** (control) | own config with `predicted_reply_oracle_hex: true`: Princess's actual reply hex, facing / movement guessed as the block does (a perfect predictor) | 1 |

10 policies × 7 arms × 2 eval seeds = **140 evals, 140,000 games**. Records under
`runs/analysis/pred_share_1207/records/` (`eval.py --out`; nothing written into the runs' `evals/`).

Why the controls: *null* is the floor (how much the frozen policy loses with no prediction at all; a foreign
predictor reads as "carries information" only above it), *oraclehex* the ceiling, and together with the own arm they
place a foreign predictor's accuracy on the policy's own accuracy-to-win line (below, step 3): is the loss what the
accuracy drop predicts, or more (the policy depends on its own predictor's quirks)? *own* rerun on this tree is the
validity control: games identical to round two's stored eval records (box, `330b77e`) means the sim of these cells is
unchanged since, and the carried-over reach numbers stay comparable.

## Hypothesis and prediction

The predictor's input is the reach-on observation (unit features, the enemy's reachable set as a mask); what it
learns is where Princess goes from that set, which depends on her unit's weapons and on the board's ridges. On the
same board a foreign pairing's predictor still knows the board's lines and Princess's general rules (close, seek
cover), so its top-1 drops but stays far above chance; across boards it loses the board-specific part.

| Quantity | Prediction | Confidence |
|---|---|---|
| foreign top-1, same board (Desert predictors on Desert pairings) | 0.35–0.55 (own 0.54–0.70) | 50 % |
| foreign top-1, other board | 0.25–0.45 | 50 % |
| Q_same (below), Preta Desert and Hunchback Desert | 0.4–0.8, central 0.6 | 50 % |
| Q_cross, same two cells | 0.1–0.5 | 50 % |
| null, same two cells | at or below reach (Q ≤ 0.2) | 60 % |
| oraclehex − own, Desert cells | +1 to +5 | 55 % |
| step-1 branch | transfers 35 %, partial 50 %, pairing-specific 15 % | — |

## Decision rule

Per policy and arm: the two eval seeds pooled (2,000 games). Per cell and arm: the mean of the two policies. reach =
the cell's `sb1202` runs' stored evals (carried over: round two, rule 0 there); own = the own arm **measured on this
tree**. Retained share of an arm: **Q = (arm − reach) / (own − reach)**, win %.

0. **Validity.** The own arm's games equal round two's stored eval records game for game (all 20 records) → the sim
   is unchanged for these cells and reach is comparable. Otherwise: shares are read against the own arm measured here
   and the difference to the stored records is reported (reach then compared across trees, flagged).
1. **Same board, read on the two cells where own − reach is large enough to carry a share (Preta Desert P +13.1,
   Hunchback Desert P +15.4; a share's SE there ≈ 0.07).** Q_same = mean over the cell's two same-board foreign
   predictors and two policies.
   - **Transfers:** Q_same ≥ 0.75 in both cells, and no single same-board predictor below 0.5 in either → a frozen
     pred policy keeps most of its gain on another pairing's predictor: **a pooled per-board predictor is worth a
     training arm with a high prior**, and the cost can be described as "a predictor per board (pending that arm)".
   - **Pairing-specific:** Q_same < 0.25 in both cells → the frozen policy needs its own pairing's predictor; the
     cost stays "a predictor per pairing" unless a trained arm shows otherwise; whether that arm is worth running
     goes by step 3 (accuracy vs quirks).
   - **Partial:** otherwise → the training arm decides (the frozen number is a lower bound); cost described as "per
     pairing today; a per-board predictor keeps ~Q of the gain frozen".
2. **Other board**, same two cells: Q_cross with the same thresholds, read as the second axis (one predictor overall
   vs per board). Other cells (P +2.2 to +3.2, own − reach within ~2 SE) are reported as win-point drops
   (own − arm) per predictor, no share read.
3. **Accuracy vs quirks** (reported per policy, Desert cells): the policy's own line through (own top-1, own win)
   and (1.0, oraclehex win) predicts a foreign arm's win from its top-1; residual = measured − predicted. Mean
   residual over the same-board foreign arms of the two read cells ≥ −3 → the loss is the accuracy drop (a better
   pooled predictor buys it back: the training arm's question is accuracy); < −3 → the policy depends on its own
   predictor beyond top-1 (the trained-with-shared arm is the only test). If oraclehex ≤ own on a policy, the line is
   not read for it.
4. **Always reported:** per policy and arm W / L / D, W − L, top-1 on the games (eval `pred_reply_acc`), rounds;
   the predictor × pairing top-1 matrix; every prediction scored.

## Tooling (this branch)

- `eval.py --predictor PATH`: play a predicted-reply checkpoint with this predictor in place of the one its config
  names (path resolved like `predicted_reply_channels`, sha256 of the file found set in the config, so the env checks
  it); refused for a checkpoint without the block. The record carries `args.predictor` and `predictor_override`
  (path, sha256, the predictor replaced, `same_as_own`). `eval.py --out FILE`: the record to this file instead of the
  run's `evals/`.
- `run_records.is_predictor_swap(record)`; `survey_table.py` and `transfer_table.py` skip such records (as `--config`
  evals are skipped), `experiments.py compare` / `md` do not take one as the run's latest eval, `show` labels it
  `[predictor swapped]`.
- `tools/analysis/pred_share.py`: `null` (the null predictor), `run` (the matrix through `eval.py`, `--workers`),
  `report` (tables and shares).
- Tests: `tests/test_pred_share.py`.

## Runs

Workstation, 2026-12-07 14:06–17:30 PST, `tools/analysis/pred_share.py run --workers 6` from the clean worktree at
`a3f7711` (branch `pred-share`; `megamek_gym/` = master `1454e6f`), CPU (`--cuda false`), compiled pathfinder
(fingerprint `f57cc0dd3a1bc2bc`, every record). **140 / 140 evals ok**, 140,000 greedy games. Records:
`runs/analysis/pred_share_1207/records/<cell>__<seed>__<arm>__seed<eval seed>.json`, the tool's table
`runs/analysis/pred_share_1207/report.md` (also below). A first launch crashed on its first job (`eval.py` defaults to
CUDA: `cudaErrorUnknown` on the shared GPU) and was stopped with no record written; `a3f7711` makes the tool pass
`--cuda false` (the box's evals ran on CPU).

**Rule 0 (validity): met.** The own arm's games are **identical, game for game, to all 20 stored round-two eval
records** (box, deploy `330b77e`, Python 3.12) — so the sim of these five cells is unchanged on master `1454e6f`, and
the carried-over reach numbers (`sb1202`, read by `pred_share.py report --reach` from their stored evals: same values
as round two) are like for like.

## Results

All numbers below measured here except *reach* (carried over: the `sb1202` evals, round two). Per policy: the two eval
seeds pooled (2,000 games); per cell: mean of the two policies; Q = (arm − reach) / (own − reach). Paired standard
error of a cell's own − arm difference (4,000 games on the same seeds, outcomes scored 1 / 0): **0.83–1.02 win
points** (the games diverge after the first different decision: only 58–72 % end with the same outcome).

### The read cells (step 1–3)

| Cell | reach | own | same-board foreign (each) | other-board (each) | null | oraclehex | Q_same | Q_cross | Q_null |
|---|---|---|---|---|---|---|---|---|---|
| Preta Desert | 64.03 | **77.15** (76.75 / 77.55) | Hbk-D 75.70 (74.90 / 76.50), Treb-D 75.75 (75.85 / 75.65) | Jenner-W 76.08, Preta-W 77.15 | **75.30** (74.75 / 75.85) | 78.70 (77.30 / 80.10) | **0.89** (0.89, 0.89) | **0.96** | 0.86 |
| Hunchback Desert | 56.65 | **72.03** (72.80 / 71.25) | Preta-D 70.70 (70.15 / 71.25), Treb-D 71.90 (73.05 / 70.75) | Jenner-W 69.65, Preta-W 69.95 | **70.38** (71.05 / 69.70) | 72.43 (71.95 / 72.90) | **0.95** (0.91, 0.99) | **0.86** | 0.89 |

- **Step 1: "transfers"** as written — Q_same ≥ 0.75 in both cells, every single same-board predictor ≥ 0.89 (per
  policy 0.83–1.07).
- **Step 2: Q_cross ≥ 0.75 in both cells too** (0.85–1.00 per predictor).
- **Step 3: the loss is the accuracy drop** — mean residual against the policy's own accuracy line over the
  same-board arms of the read policies **−0.08** (≥ −3; Hunchback Desert 9401 not read: its oraclehex 71.95 is below
  its own 72.80).
- **But the null control reads the same as the foreign predictors.** A predictor that names a fixed hex and reads
  nothing keeps Q 0.86 / 0.89: the frozen policies lose **1.85 / 1.65 points** (paired SE 0.96 / 0.99) with *no*
  prediction, and a same-board foreign predictor costs 0.1–1.5 of those points. The rule's branch fires, but not for
  the reason the rule assumed (a foreign predictor carrying the pairing's information): on these policies **the
  predictor itself is worth ~2 win points of a +13 / +15 point column**, and a foreign one keeps part of those 2.

### What the predictor is worth to a frozen pred policy (all five cells)

| Cell | P = own − reach (round two) | own − null (SE) | oraclehex − own (SE) | worst foreign: own − arm (SE) |
|---|---|---|---|---|
| Trebuchet Desert | +3.20 | +1.85 (0.92) | +1.05 (0.89) | Jenner-W **+5.85** (0.95), Preta-W +3.62 (0.94) |
| Preta Desert | +13.13 | +1.85 (0.96) | +1.55 (0.92) | Hbk-D +1.45 (0.94) |
| Hunchback Desert | +15.38 | +1.65 (0.99) | +0.40 (0.99) | Jenner-W +2.38 (1.02) |
| Jenner Woodland | +2.20 | +1.60 (0.91) | +0.07 (0.90) | Preta-W +0.88 (0.91) |
| Preta Woodland | +2.43 | +1.52 (0.86) | +0.83 (0.83) | Hbk-D **+2.90** (0.86) |
| **mean of 5** | +7.27 | **+1.69** (~0.4) | **+0.78** (~0.4) | — |

- The predictor's whole contribution to a frozen policy (own − null) is **+1.5 to +1.9 in every cell** (9 of 10
  policies above null), and a perfect predictor (oraclehex) adds **+0.1 to +1.6** more: the accuracy-to-win slope
  of these policies is **0.1–0.6 win points per 10 top-1 points** (one policy negative), below the 2026-11-20 dose
  result's ~1.1 (that measurement was on the old half-heat sim and Woodland Preta vs Hunchback).
- **A foreign predictor can be worse than none**: the Trebuchet Desert policies lose 5.85 points on the Jenner
  Woodland predictor (both policies: 71.90 / 73.90 vs 78.85 / 78.65) and 3.62 on the Preta Woodland one, 4.0 / 1.8
  below the null; the Preta Woodland policies lose 2.90 on the Hunchback Desert predictor (1.4 below null). All
  three are other-board predictors with low top-1 there (0.23 / 0.33 / 0.16). Same-board foreign predictors are never
  worse than the null by more than 0.6 (within one SE).
- So for the gap cells, **~85–90 % of the pred column's gain over reach is present in the frozen policy with a
  prediction that reads nothing on moves-first rounds.** The block still carries information then: on moves-second rounds (about
  half the decisions; the block is the oracle's moves-second planes at the enemy's known hex, predictor not
  consulted) and the planes' own-side geometry. Which of those — or the training itself (a policy that learned with
  the block) — carries the +13 / +15 is not measured here (follow-up 1).

### Top-1 of each predictor on each pairing (eval `pred_reply_acc`, the pairing's two pred policies' games)

| Predictor \ pairing | Treb D | Preta D | Hbk D | Jenner W | Preta W |
|---|---|---|---|---|---|
| Treb Desert | **0.704** | 0.377 | 0.634 | 0.301 | 0.303 |
| Preta Desert | 0.372 | **0.542** | 0.422 | 0.355 | 0.382 |
| Hbk Desert | 0.517 | 0.192 | **0.703** | 0.208 | 0.155 |
| Jenner Woodland | 0.232 | 0.384 | 0.300 | **0.696** | 0.431 |
| Preta Woodland | 0.329 | 0.480 | 0.386 | 0.455 | **0.571** |
| null | 0.140 | 0.081 | 0.260 | 0.131 | 0.084 |

Each predictor is best on its own pairing (diagonal, 0.54–0.70). Off it, 0.16–0.63: the two medium mechs on Desert
share most (Treb ↔ Hbk 0.52 / 0.63), the Hunchback predictor transfers worst (0.16–0.21 off Desert Hunchback /
Trebuchet), and the Preta Woodland predictor does 0.48 on Preta Desert (same pairing, other board) against 0.37 /
0.19 from the Desert predictors of other pairings. A predictor trained on one pairing is not a shared predictor; a
pooled one would have to learn several.

### Predictions scored

| Prediction | Measured | Scored |
|---|---|---|
| foreign top-1 same board 0.35–0.55 | Desert 0.19–0.63 (3 of 6 in range), Woodland 0.43 / 0.46 | partly (wider both ways) |
| foreign top-1 other board 0.25–0.45 | 0.16–0.48 (9 of 12 in range) | mostly confirmed |
| Q_same 0.4–0.8 | 0.89 / 0.95 | **missed** (higher) |
| Q_cross 0.1–0.5 | 0.96 / 0.86 | **missed** (higher) |
| null at or below reach (Q ≤ 0.2) | Q 0.86 / 0.89 | **missed, far** — the central finding |
| oraclehex − own, Desert +1 to +5 | +1.05 / +1.55 / +0.40 | 2 of 3 |
| branch: transfers 35 % / partial 50 % / pairing-specific 15 % | transfers | at its prior, for another reason |

The prediction assumed the frozen policy's gain runs through the predicted hex; it mostly does not.

## Conclusion

On the deployed sim (games identical to round two's), the file-97 predicted-reply policies keep **0.89 / 0.95 of
their gain over reach on another Desert pairing's predictor and 0.96 / 0.86 on a Woodland one** (Preta / Hunchback
Desert, the two cells where the gain is large): the rule's **"transfers"** branch. The control decides how to read
it: **with a predictor that reads nothing they keep 0.86 / 0.89**. Across all five cells the predictor is worth
**+1.7 win points (mean; +1.5 to +1.9 per cell) to the frozen policy that was trained with it**, a perfect one +0.8
more; a same-board foreign predictor costs 0–1.5 of the 1.7, and an other-board one with a poor top-1 can cost more
than having none (Trebuchet Desert −5.9 on the Jenner Woodland predictor). Top-1 off the own pairing is 0.16–0.63.

What changes:

- **Per-pairing cost, as described to the user:** the ~6 h per-pairing predictor buys about 2 win points of a pred
  policy that was trained with it; the column's +13 to +15 on Preta / Hunchback Desert is not, for the most part,
  carried by the predicted hex at decision time. So "a predictor per pairing" is a real but small cost item, not the
  thing the gain depends on.
- **A shared / pooled predictor training arm is not the next experiment.** Frozen, a same-board predictor already
  keeps almost everything a predictor gives, so a pooled-predictor arm could at best recover ~1–2 points per cell.
  The question this result opens is cheaper and bigger: what carries the pred column's gain — the moves-second
  exchange planes (exact, no predictor), the block's own-side geometry, or training with the block — and could a
  column without any predictor (null predictor, or the block on moves-second rounds only) be the recipe at no
  predictor cost? Follow-up 1.
- **Limit (as stated before the run):** a frozen policy on a foreign predictor is a lower bound on a policy trained
  with it. Here the lower bound already sits within ~1.5 points of the own predictor, so the bound is tight on the
  same board; across boards the bound is loose where the foreign predictor misleads (Trebuchet Desert).

No default, recipe, BASELINES column or design statement changed.

## Next steps

1. **What carries the pred column's gain** (BACKLOG, proposed): eval-only ablations of the frozen pred policies on
   Preta / Hunchback Desert — the block zeroed on moves-first rounds, on moves-second rounds, everywhere — against
   own and null (this entry). Needs one eval-only diagnostic switch in the env (`predicted_reply_ablate: none |
   first | second | all`), tests, ~2 h of workstation evals. If the moves-second planes / own-side geometry carry
   it, a training arm with **no predictor** (the block on moves-second rounds only, or the null predictor) is the
   cost-free candidate recipe (box, 2 cells × 2 seeds, ~2.5× reach).
2. **Pred column with the null predictor, trained** (proposed, after 1 unless 1 is skipped): does a policy trained
   with a predictor that reads nothing reach the pred column's level? Box, Preta / Hunchback Desert × 2 seeds, pred-
   arm cost without the 6 h predictor. Decides whether the predictor is needed at all for the recipe.
3. The pooled-predictor training arm (the BACKLOG row's original follow-up): **not proposed** — capped at the ~2
   points a predictor is worth (above).

## Per policy and arm (the tool's table, `pred_share.py report`)

W / L / D % of the policy's 2,000 games, W − L points, top-1 = eval `pred_reply_acc`; the second table: per cell and arm, reach = the `sb1202` evals, share = (arm − reach) / (own − reach).

| Cell | Seed | Arm | Class | W % | L % | D % | W − L | top-1 | games |
|---|---|---|---|---|---|---|---|---|---|
| hbk-desert | 9401 | hbk-desert | own | 72.80 | 18.90 | 8.30 | +53.90 | 0.691 | 2000 |
| hbk-desert | 9401 | preta-desert | same-board | 70.15 | 21.05 | 8.80 | +49.10 | 0.433 | 2000 |
| hbk-desert | 9401 | treb-desert | same-board | 73.05 | 19.05 | 7.90 | +54.00 | 0.638 | 2000 |
| hbk-desert | 9401 | jenner-woodland | other-board | 68.20 | 22.90 | 8.90 | +45.30 | 0.304 | 2000 |
| hbk-desert | 9401 | preta-woodland | other-board | 70.20 | 21.10 | 8.70 | +49.10 | 0.397 | 2000 |
| hbk-desert | 9401 | oraclehex | oraclehex | 71.95 | 20.20 | 7.85 | +51.75 | 0.984 | 2000 |
| hbk-desert | 9401 | null | null | 71.05 | 20.95 | 8.00 | +50.10 | 0.249 | 2000 |
| hbk-desert | 9402 | hbk-desert | own | 71.25 | 20.00 | 8.75 | +51.25 | 0.714 | 2000 |
| hbk-desert | 9402 | preta-desert | same-board | 71.25 | 21.45 | 7.30 | +49.80 | 0.411 | 2000 |
| hbk-desert | 9402 | treb-desert | same-board | 70.75 | 21.50 | 7.75 | +49.25 | 0.629 | 2000 |
| hbk-desert | 9402 | jenner-woodland | other-board | 71.10 | 21.80 | 7.10 | +49.30 | 0.295 | 2000 |
| hbk-desert | 9402 | preta-woodland | other-board | 69.70 | 22.70 | 7.60 | +47.00 | 0.374 | 2000 |
| hbk-desert | 9402 | oraclehex | oraclehex | 72.90 | 19.30 | 7.80 | +53.60 | 0.984 | 2000 |
| hbk-desert | 9402 | null | null | 69.70 | 23.15 | 7.15 | +46.55 | 0.270 | 2000 |
| jenner-woodland | 9401 | jenner-woodland | own | 79.60 | 19.05 | 1.35 | +60.55 | 0.690 | 2000 |
| jenner-woodland | 9401 | preta-woodland | same-board | 79.30 | 18.90 | 1.80 | +60.40 | 0.452 | 2000 |
| jenner-woodland | 9401 | hbk-desert | other-board | 78.50 | 19.85 | 1.65 | +58.65 | 0.205 | 2000 |
| jenner-woodland | 9401 | preta-desert | other-board | 79.05 | 19.80 | 1.15 | +59.25 | 0.354 | 2000 |
| jenner-woodland | 9401 | treb-desert | other-board | 78.50 | 19.80 | 1.70 | +58.70 | 0.295 | 2000 |
| jenner-woodland | 9401 | oraclehex | oraclehex | 79.50 | 18.40 | 2.10 | +61.10 | 0.917 | 2000 |
| jenner-woodland | 9401 | null | null | 77.40 | 21.05 | 1.55 | +56.35 | 0.145 | 2000 |
| jenner-woodland | 9402 | jenner-woodland | own | 79.45 | 18.20 | 2.35 | +61.25 | 0.703 | 2000 |
| jenner-woodland | 9402 | preta-woodland | same-board | 78.00 | 20.30 | 1.70 | +57.70 | 0.458 | 2000 |
| jenner-woodland | 9402 | hbk-desert | other-board | 79.80 | 18.75 | 1.45 | +61.05 | 0.210 | 2000 |
| jenner-woodland | 9402 | preta-desert | other-board | 80.10 | 17.85 | 2.05 | +62.25 | 0.357 | 2000 |
| jenner-woodland | 9402 | treb-desert | other-board | 79.20 | 19.15 | 1.65 | +60.05 | 0.306 | 2000 |
| jenner-woodland | 9402 | oraclehex | oraclehex | 79.70 | 18.20 | 2.10 | +61.50 | 0.898 | 2000 |
| jenner-woodland | 9402 | null | null | 78.45 | 20.10 | 1.45 | +58.35 | 0.117 | 2000 |
| preta-desert | 9401 | preta-desert | own | 76.75 | 13.70 | 9.55 | +63.05 | 0.536 | 2000 |
| preta-desert | 9401 | hbk-desert | same-board | 74.90 | 16.05 | 9.05 | +58.85 | 0.193 | 2000 |
| preta-desert | 9401 | treb-desert | same-board | 75.85 | 14.00 | 10.15 | +61.85 | 0.360 | 2000 |
| preta-desert | 9401 | jenner-woodland | other-board | 75.70 | 13.80 | 10.50 | +61.90 | 0.380 | 2000 |
| preta-desert | 9401 | preta-woodland | other-board | 76.35 | 13.60 | 10.05 | +62.75 | 0.470 | 2000 |
| preta-desert | 9401 | oraclehex | oraclehex | 77.30 | 12.70 | 10.00 | +64.60 | 0.988 | 2000 |
| preta-desert | 9401 | null | null | 74.75 | 16.30 | 8.95 | +58.45 | 0.080 | 2000 |
| preta-desert | 9402 | preta-desert | own | 77.55 | 13.60 | 8.85 | +63.95 | 0.548 | 2000 |
| preta-desert | 9402 | hbk-desert | same-board | 76.50 | 14.25 | 9.25 | +62.25 | 0.191 | 2000 |
| preta-desert | 9402 | treb-desert | same-board | 75.65 | 14.90 | 9.45 | +60.75 | 0.394 | 2000 |
| preta-desert | 9402 | jenner-woodland | other-board | 76.45 | 14.05 | 9.50 | +62.40 | 0.389 | 2000 |
| preta-desert | 9402 | preta-woodland | other-board | 77.95 | 12.70 | 9.35 | +65.25 | 0.491 | 2000 |
| preta-desert | 9402 | oraclehex | oraclehex | 80.10 | 11.20 | 8.70 | +68.90 | 0.986 | 2000 |
| preta-desert | 9402 | null | null | 75.85 | 15.60 | 8.55 | +60.25 | 0.081 | 2000 |
| preta-woodland | 9401 | preta-woodland | own | 84.10 | 11.25 | 4.65 | +72.85 | 0.571 | 2000 |
| preta-woodland | 9401 | jenner-woodland | same-board | 83.40 | 12.45 | 4.15 | +70.95 | 0.432 | 2000 |
| preta-woodland | 9401 | hbk-desert | other-board | 80.20 | 14.15 | 5.65 | +66.05 | 0.155 | 2000 |
| preta-woodland | 9401 | preta-desert | other-board | 84.80 | 10.80 | 4.40 | +74.00 | 0.378 | 2000 |
| preta-woodland | 9401 | treb-desert | other-board | 82.65 | 12.30 | 5.05 | +70.35 | 0.312 | 2000 |
| preta-woodland | 9401 | oraclehex | oraclehex | 85.25 | 9.70 | 5.05 | +75.55 | 0.974 | 2000 |
| preta-woodland | 9401 | null | null | 80.50 | 14.70 | 4.80 | +65.80 | 0.086 | 2000 |
| preta-woodland | 9402 | preta-woodland | own | 82.65 | 12.55 | 4.80 | +70.10 | 0.570 | 2000 |
| preta-woodland | 9402 | jenner-woodland | same-board | 84.15 | 11.10 | 4.75 | +73.05 | 0.429 | 2000 |
| preta-woodland | 9402 | hbk-desert | other-board | 80.75 | 14.45 | 4.80 | +66.30 | 0.155 | 2000 |
| preta-woodland | 9402 | preta-desert | other-board | 81.80 | 13.50 | 4.70 | +68.30 | 0.387 | 2000 |
| preta-woodland | 9402 | treb-desert | other-board | 82.90 | 11.35 | 5.75 | +71.55 | 0.294 | 2000 |
| preta-woodland | 9402 | oraclehex | oraclehex | 83.15 | 12.10 | 4.75 | +71.05 | 0.974 | 2000 |
| preta-woodland | 9402 | null | null | 83.20 | 12.05 | 4.75 | +71.15 | 0.082 | 2000 |
| treb-desert | 9401 | treb-desert | own | 78.85 | 15.55 | 5.60 | +63.30 | 0.688 | 2000 |
| treb-desert | 9401 | hbk-desert | same-board | 77.95 | 16.60 | 5.45 | +61.35 | 0.495 | 2000 |
| treb-desert | 9401 | preta-desert | same-board | 76.45 | 17.75 | 5.80 | +58.70 | 0.365 | 2000 |
| treb-desert | 9401 | jenner-woodland | other-board | 71.90 | 21.35 | 6.75 | +50.55 | 0.223 | 2000 |
| treb-desert | 9401 | preta-woodland | other-board | 76.65 | 16.95 | 6.40 | +59.70 | 0.311 | 2000 |
| treb-desert | 9401 | oraclehex | oraclehex | 79.95 | 15.15 | 4.90 | +64.80 | 0.977 | 2000 |
| treb-desert | 9401 | null | null | 77.35 | 17.70 | 4.95 | +59.65 | 0.145 | 2000 |
| treb-desert | 9402 | treb-desert | own | 78.65 | 16.00 | 5.35 | +62.65 | 0.719 | 2000 |
| treb-desert | 9402 | hbk-desert | same-board | 78.00 | 16.00 | 6.00 | +62.00 | 0.540 | 2000 |
| treb-desert | 9402 | preta-desert | same-board | 76.80 | 18.15 | 5.05 | +58.65 | 0.378 | 2000 |
| treb-desert | 9402 | jenner-woodland | other-board | 73.90 | 21.00 | 5.10 | +52.90 | 0.240 | 2000 |
| treb-desert | 9402 | preta-woodland | other-board | 73.60 | 19.85 | 6.55 | +53.75 | 0.348 | 2000 |
| treb-desert | 9402 | oraclehex | oraclehex | 79.65 | 15.10 | 5.25 | +64.55 | 0.983 | 2000 |
| treb-desert | 9402 | null | null | 76.45 | 17.40 | 6.15 | +59.05 | 0.134 | 2000 |

| Cell | reach | Arm | Class | W % (s1 / s2) | mean | W − L mean | top-1 mean | share of own − reach |
|---|---|---|---|---|---|---|---|---|
| hbk-desert | 56.65 | hbk-desert | own | 72.80 / 71.25 | 72.03 | +52.58 | 0.703 | 1.00 |
| hbk-desert | 56.65 | preta-desert | same-board | 70.15 / 71.25 | 70.70 | +49.45 | 0.422 | 0.91 |
| hbk-desert | 56.65 | treb-desert | same-board | 73.05 / 70.75 | 71.90 | +51.62 | 0.634 | 0.99 |
| hbk-desert | 56.65 | jenner-woodland | other-board | 68.20 / 71.10 | 69.65 | +47.30 | 0.300 | 0.85 |
| hbk-desert | 56.65 | preta-woodland | other-board | 70.20 / 69.70 | 69.95 | +48.05 | 0.386 | 0.87 |
| hbk-desert | 56.65 | oraclehex | oraclehex | 71.95 / 72.90 | 72.43 | +52.67 | 0.984 | 1.03 |
| hbk-desert | 56.65 | null | null | 71.05 / 69.70 | 70.38 | +48.33 | 0.260 | 0.89 |
| jenner-woodland | 77.32 | jenner-woodland | own | 79.60 / 79.45 | 79.53 | +60.90 | 0.696 | 1.00 |
| jenner-woodland | 77.32 | preta-woodland | same-board | 79.30 / 78.00 | 78.65 | +59.05 | 0.455 | 0.60 |
| jenner-woodland | 77.32 | hbk-desert | other-board | 78.50 / 79.80 | 79.15 | +59.85 | 0.208 | 0.83 |
| jenner-woodland | 77.32 | preta-desert | other-board | 79.05 / 80.10 | 79.57 | +60.75 | 0.355 | 1.02 |
| jenner-woodland | 77.32 | treb-desert | other-board | 78.50 / 79.20 | 78.85 | +59.38 | 0.301 | 0.69 |
| jenner-woodland | 77.32 | oraclehex | oraclehex | 79.50 / 79.70 | 79.60 | +61.30 | 0.907 | 1.03 |
| jenner-woodland | 77.32 | null | null | 77.40 / 78.45 | 77.93 | +57.35 | 0.131 | 0.27 |
| preta-desert | 64.02 | preta-desert | own | 76.75 / 77.55 | 77.15 | +63.50 | 0.542 | 1.00 |
| preta-desert | 64.02 | hbk-desert | same-board | 74.90 / 76.50 | 75.70 | +60.55 | 0.192 | 0.89 |
| preta-desert | 64.02 | treb-desert | same-board | 75.85 / 75.65 | 75.75 | +61.30 | 0.377 | 0.89 |
| preta-desert | 64.02 | jenner-woodland | other-board | 75.70 / 76.45 | 76.08 | +62.15 | 0.384 | 0.92 |
| preta-desert | 64.02 | preta-woodland | other-board | 76.35 / 77.95 | 77.15 | +64.00 | 0.480 | 1.00 |
| preta-desert | 64.02 | oraclehex | oraclehex | 77.30 / 80.10 | 78.70 | +66.75 | 0.987 | 1.12 |
| preta-desert | 64.02 | null | null | 74.75 / 75.85 | 75.30 | +59.35 | 0.081 | 0.86 |
| preta-woodland | 80.95 | preta-woodland | own | 84.10 / 82.65 | 83.38 | +71.47 | 0.571 | 1.00 |
| preta-woodland | 80.95 | jenner-woodland | same-board | 83.40 / 84.15 | 83.78 | +72.00 | 0.431 | 1.16 |
| preta-woodland | 80.95 | hbk-desert | other-board | 80.20 / 80.75 | 80.47 | +66.17 | 0.155 | -0.20 |
| preta-woodland | 80.95 | preta-desert | other-board | 84.80 / 81.80 | 83.30 | +71.15 | 0.382 | 0.97 |
| preta-woodland | 80.95 | treb-desert | other-board | 82.65 / 82.90 | 82.78 | +70.95 | 0.303 | 0.75 |
| preta-woodland | 80.95 | oraclehex | oraclehex | 85.25 / 83.15 | 84.20 | +73.30 | 0.974 | 1.34 |
| preta-woodland | 80.95 | null | null | 80.50 / 83.20 | 81.85 | +68.47 | 0.084 | 0.37 |
| treb-desert | 75.55 | treb-desert | own | 78.85 / 78.65 | 78.75 | +62.97 | 0.704 | 1.00 |
| treb-desert | 75.55 | hbk-desert | same-board | 77.95 / 78.00 | 77.97 | +61.67 | 0.517 | 0.76 |
| treb-desert | 75.55 | preta-desert | same-board | 76.45 / 76.80 | 76.62 | +58.67 | 0.372 | 0.34 |
| treb-desert | 75.55 | jenner-woodland | other-board | 71.90 / 73.90 | 72.90 | +51.72 | 0.232 | -0.83 |
| treb-desert | 75.55 | preta-woodland | other-board | 76.65 / 73.60 | 75.12 | +56.73 | 0.329 | -0.13 |
| treb-desert | 75.55 | oraclehex | oraclehex | 79.95 / 79.65 | 79.80 | +64.67 | 0.980 | 1.33 |
| treb-desert | 75.55 | null | null | 77.35 / 76.45 | 76.90 | +59.35 | 0.140 | 0.42 |
