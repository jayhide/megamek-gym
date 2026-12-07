# Predictor shared across pairings: frozen pred policies on another cell's predictor

Date: 2026-12-07 · Status: in-progress (entry and rule committed before the measurement)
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

## Results

## Conclusion

## Next steps
