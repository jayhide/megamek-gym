# What carries the pred column's gain: the predicted-reply block ablated in frozen pred policies

> **Bottom line** — *What carries the predicted-reply gain* · kind `diagnostic` · verdict `measured`
> **Q:** Which part of the predicted-reply block, on which decisions, do the frozen Preta / Hunchback Desert pred policies depend on?
> **A:** They need the block (all flattened: -19 / -18, below reach) but not its predicted half (-2.1 / -0.2): they read the known-hex half's exchange planes. A predictor-free block became the next training arm.

Date: 2026-12-07 · Status: **concluded 2026-12-07 — the frozen pred policies read the block heavily (all-flat: −19.2 / −18.1, below reach), but the predicted half is replaceable (≤ 2 points: a fixed hex (null, predictor-free) or the predicted half's ranking removed (pred-flat, not predictor-free)); what they read is the known-hex block, mostly its expected-exchange planes. A predictor-free block is a candidate training arm; whether it carries the +13 / +15 only training can say** (the same ablation drops pred policies below reach in cells where the column gains nothing)
Git: megamek-gym branch `pred-ablate` off master `7c00121` (an eval-only diagnostic switch in the env, a tool, tests,
this entry; no change to the agent, the trainer, the reward or the default observation); megamek unchanged (no Java).
Workstation, sim only, clean worktree, compiled pathfinder built for the worktree.

## Question

BACKLOG row "What carries the pred column's gain (eval-only ablation)", proposed by
[pred share](2026-12-07-pred-share.md). The predicted-reply policies of round two beat the reach policies by
**+13.13 (Preta Desert) and +15.38 (Hunchback Desert)** greedy win points
([round two](2026-12-06-oracle-gap-round-two.md)), yet the same frozen pred policies keep **0.86 / 0.89** of that gain
with a predictor that reads nothing (pred share, null arm). **What in the pred arm carries the gain?** Eval-only, on
the file-97 checkpoints; nothing trained.

What it changes: whether a **predictor-free variant of the block** (opponent-agnostic by the design rule, no
per-pairing ~6 h predictor) is a candidate recipe arm. That training arm is a later, separate decision.

## Non-observation explanations (checked before the measurement, from the records)

The pred / oracle runs (file 97, deploy `330b77e`) and the reach comparators (`sb1202`, file 90, `609ff52`) differ in
time and queue. Checked:

| Possible confound | Finding | Source |
|---|---|---|
| Sim | Same: game-hash gate on `ca14ad2` (= `330b77e`'s `megamek_gym/`) IDENTICAL to the reach runs' sim (round two, rule 0); same compiled pathfinder fingerprint `82d9db2d1d6c7169` in all 12 run records (reach, pred, oracle × 2 cells × 2 seeds); pred share's own arm reproduced round two's eval records game for game on master `1454e6f` | round two "Runs"; `run.json` `pathfind` |
| Trainer | Same code: `git diff 609ff52 330b77e -- train_ppo.py megamek_gym/agent.py megamek_gym/observation.py megamek_gym/reward.py megamek_gym/resources.py` is empty. **The training-seeding fix (`bf262c5`, `d6801aa`, BACKLOG "Fix batch 2026-12-06") is not an ancestor of `330b77e`** (nor of `609ff52`): reach, oracle and pred all trained with the old, unseeded env-worker RNGs. The other differences in the range are `rl_physical` (config key, `none` = the old behaviour, written into the pred / oracle configs) and a `playwright` dev dependency | `git merge-base --is-ancestor` |
| Config | Identical except `exp_name`, `rl_physical: none` (absent = `none` by `LEGACY_DEFAULTS`) and the block's own keys (`predicted_reply_channels` + sha256; `princess_reply_channels` for oracle) | `diff runs/<reach>/config.yaml runs/<pred>/config.yaml` |
| Budget | Same: 616 updates, 2,996,224 steps, every run | `run.json` `progress` |
| Image / threads | Same image `megamek-gym:dev`, 2 torch threads per lane | `run.json` |
| Seed luck | Reach seeds 63.95 / 64.10 (Preta) and 58.30 / 55.00 (Hunchback); pred 76.75 / 77.55 and 72.80 / 71.25: every pred seed ≥ 13 points above every reach seed | round two |

So the reach comparator is like for like for these cells: same sim, trainer, config except the block, budget, image.
What differs between the arms is the block (its input at decision time, and its effect on training).

**File 98 (`ds1206`, box, running):** its finished runs are the Desert stall-price arms (`tc02x6m`: `time_cost 0.2` and
6M steps; trained on `3a162de`, with the seeding fix). They are reach-layout policies but not the reach recipe (two
deltas), so they are **not** a same-deploy reach comparator for this question; their numbers (Preta 63.5 / 63.7,
Hunchback 68.2 / 71.65 win %, carried over from their eval records) are context only. A like-for-like reach
comparator on a new deploy would be the `sb1202` config unchanged, 2 seeds, trained in the same queue as the pred arm
(and, after the seeding fix, with seeds that reproduce).

## What the block holds (megamek_gym/sim/pred_reply.py)

Four planes at every RL destination hex: distance to the enemy at the firing phase / 20, LOS, expected damage
enemy → RL / 20, RL → enemy / 20 (`reply.Reply.channels`), zero elsewhere.

- **Predicted decisions** (the RL unit moves first and the enemy can move; the predictor consulted): the planes at
  the predictor's argmax hex (enemy ghosted facing the candidate, cheapest move there).
- **Known decisions** (the RL unit moves second, or the enemy cannot move): the planes at the enemy's actual hex — the
  oracle's moves-second planes, no predictor. Here planes 0 / 1 equal reach channels 1 / 3 (min = max range,
  LOS fraction 0 / 1 over a one-hex set) — exactly with the standing table (`obs_los_rule` off, as in every policy
  here); under `obs_los_rule` they can differ at a prone RL unit's own hex, where the two blocks read different
  representative moves (the reply block's: facing toward the enemy first, possibly the stay, prone; the reach
  block's: the encoder's lowest-MP group, possibly a get-up in place, standing) — pinned by
  `tests/test_pred_ablate.py::TestKnownPlanesAreReach` (fix-up 2026-12-08). **Only the two expected-damage planes are
  new information.**

## Method: an eval-only ablation switch

New config keys (sim, eval configs only; `train_ppo.py` refuses them):

- `predicted_reply_ablate: none | predicted | known | all` — which decisions are ablated (by the block's own
  classification above; default `none`, bit-identical).
- `predicted_reply_ablate_kind: flat | zero | stay` —
  - `flat`: each ablated plane takes, at every destination hex, its mean over this observation's destination hexes
    (the ranking information removed; the level stays in distribution for the distance and expected-damage planes,
    **not for the LOS plane**, which the policy only ever saw as 0 / 1 at a destination and which flat sets to the
    fraction of destinations with LOS; correction 2026-12-08). **Flat is not predictor-free** on predicted decisions:
    the mean is over planes computed at the predictor's hexes, so its level still carries the predictor's output;
  - `zero`: each ablated plane 0 at the destination hexes (as off-destination; out of distribution — a control);
  - `stay` (predicted decisions only): the planes computed with the enemy ghosted at its **current** hex, facing and
    no movement (the block the code writes when the enemy cannot move) — a **predictor-free** block.
- `predicted_reply_ablate_planes`: the planes ablated (default all four).

The eval record carries the switch (`pred_reply_ablation`).

**Caveat (stated before the run):** a decision-time ablation measures how much the frozen policy *reads* an input,
not how much information the input adds. A duplicated input (planes 0 / 1 on known decisions) can still cost when
ablated, because the weights read the block's copy; and a policy trained without the block could have learned the
same thing elsewhere. A large total-ablation cost says the block is the channel the policy uses; a small one says
the gain is carried by training (the policy differs from reach elsewhere), not by the block's values at decision time.

## Arms

Policies: `cnn-mir-{preta,hbk}-desert-pred-og1206__940{1,2}` (`checkpoints/latest.pt`, update 616), eval seeds 1 and 2,
1,000 greedy games each (`eval.py --deterministic --cuda false`, own config + the arm's keys), records with `--out`
under `runs/analysis/pred_ablate_1207/records/`.

| Arm | ablate / kind / planes | Question |
|---|---|---|
| **own** | none | validity: games identical to pred share's own records (then pred share's null records are reused) |
| **all-flat** | all / flat / 0–3 | the block's whole decision-time content |
| **known-flat** | known / flat / 0–3 | the known-hex (moves-second) planes |
| **pred-flat** | predicted / flat / 0–3 | the predicted planes |
| **known-flat-exp** | known / flat / 2, 3 | the only new information on known decisions |
| **all-flat-geo** | all / flat / 0, 1 | distance + LOS planes |
| **all-flat-exp** | all / flat / 2, 3 | expected-exchange planes |
| **pred-stay** | predicted / stay / 0–3 | predictor-free block on predicted decisions |
| **all-zero** | all / zero / 0–3 | control: out-of-distribution ablation vs `flat` |
| null | (pred share, carried over if own is identical) | predictor reads nothing |

4 policies × 9 arms × 2 eval seeds = 72 evals. Context arms on the three cells with small P (Trebuchet Desert,
Jenner Woodland, Preta Woodland, pred share's policies): all-flat and pred-stay = 24 evals. 96 evals, 96,000 games,
8 processes.

## Hypothesis and prediction

The pred policy was trained on a block whose known-hex half is exact and whose predicted half is right ~55–70 % of
the time; the exchange planes summarise weapon ranges, arcs and to-hit at each destination, which the reach layout
leaves the network to learn. Expected: the policy reads the block (all-flat costs a large share of the gain), mostly
its exchange planes, more on known decisions (exact there) than on predicted ones (the null arm already showed the
predicted hex is worth ~2 points).

| Quantity | Prediction | Confidence |
|---|---|---|
| R_all = (all-flat − reach) / (own − reach), both cells | 0.2–0.6, central 0.4 | 50 % |
| D(known-flat) > D(pred-flat) | yes | 55 % |
| D(all-flat-exp) > D(all-flat-geo) | yes | 60 % |
| Q(pred-stay) within ±0.1 of Q(null) | yes | 50 % |
| all-zero below all-flat by > 3 points | yes | 55 % |
| step-1 branch | block 55 %, partial 30 %, training 15 % | — |

## Decision rule

Per policy and arm: the two eval seeds pooled (2,000 games). Per cell and arm: mean of the two policies. reach = the
`sb1202` evals (carried over, like for like above); own = measured here. D(arm) = own − arm (win points);
Q(arm) = (arm − reach) / (own − reach). A cell difference of two arms has a paired SE of ~0.9–1.0 points
(pred share).

0. **Validity.** own identical to pred share's own records game for game (8 records) → pred share's null records are
   reused as this tree's. Otherwise null is not read and the difference is reported.
1. **Is the gain carried by the block at decision time?** (Preta and Hunchback Desert)
   - **Block:** R_all ≤ 0.5 in both cells → the frozen policy's gain runs through the block's values. Go to 2–4.
   - **Training:** R_all ≥ 0.75 in both cells → the block's values at decision time carry little; the gain was made
     in training (a better-trained network, critic or representation), and a predictor-free block can only be
     tested by training (null-predictor or known-only arm). Steps 2–4 are reported, not read.
   - **Partial:** otherwise; 2–4 read on what there is.
2. **Which decisions.** known carries if D(known-flat) ≥ 0.6·D(all-flat) and D(pred-flat) ≤ 0.4·D(all-flat) in
   both cells; predicted carries symmetrically; else both (D(known-flat) + D(pred-flat) vs D(all-flat) reported).
3. **Which planes.** exchange if D(all-flat-exp) ≥ 2·D(all-flat-geo) and D(all-flat-exp) ≥ 3 in both cells; geometry
   symmetrically; else both. On known decisions, D(known-flat-exp) vs D(known-flat) says whether the new information
   there (exp planes) or the duplicated planes carry.
4. **Predictor-free candidate.** A predictor-free block is a **candidate training arm** if, in both cells, the
   policy loses ≤ 3 points with the predicted half replaced predictor-free (D(pred-stay) ≤ 3 or D(null) ≤ 3) **and**
   step 1 is not "training". Which variant: stay (enemy at its current hex: rules-only) if D(pred-stay) ≤ D(null) +
   1, else the null predictor. Not a candidate if D(pred-stay) and D(null) both > 5 in either cell.
5. **Control.** If all-zero and all-flat differ by > 3 points in a cell, zero ablations there are read as partly
   out-of-distribution (the rule uses `flat`).
6. **Always reported:** per policy and arm W / L / D, W − L; the share of decisions per class (predicted vs known,
   from `pred_reply_valid` and episode lengths); the context cells' D(all-flat), D(pred-stay); every prediction scored.


## Runs

Workstation, 2026-12-07 17:46–19:11 PST, `tools/analysis/pred_ablate.py run --workers 8` from the clean worktree at
`834fabf` (branch `pred-ablate`; `megamek_gym/` = master `7c00121` + the switch), CPU (`--cuda false`), compiled
pathfinder (fingerprint `f57cc0dd3a1bc2bc`, every record; `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). **108 / 108 evals
ok**, 108,000 greedy games. Records: `runs/analysis/pred_ablate_1207/records/<cell>__<seed>__<arm>__seed<s>.json`
(each ablated record names its `pred_reply_ablation`), the tool's table `runs/analysis/pred_ablate_1207/report.md`,
arm configs under `configs/` there. Game-hash gate with the switch in the tree (off): `game_hashes.json` 296 games and
`game_hashes_long.json` 64 games **IDENTICAL** (compiled form).

**Rule 0 (validity): met.** All 20 own records (ten policies × two eval seeds) are **identical game for game** to pred
share's own-predictor records (`pred_ablate.py same`), so pred share's `null` records are this tree's and are read as
the null arm (carried over); reach = the `sb1202` evals (carried over; like for like, section above).

Decision classes: predicted decisions are **0.474–0.498 of all decisions** in every policy and arm (all 108 records; 0.479–0.498 in the two read cells) (eval
`pred_reply_valid` / steps); known ≈ the other half.

## Results

Measured here unless marked; null = pred share (same games as this tree, rule 0); reach = `sb1202` (carried over).
Per policy: two eval seeds pooled (2,000 games); per cell: mean of the two policies. D = own − arm (win points), its
paired SE over the cell's 4,000 games (same seeds, outcome 1 / 0); Q = (arm − reach) / (own − reach).

### The read cells

| Arm | Preta Desert W % (9401 / 9402) | D (SE) | Q | Hunchback Desert W % (9401 / 9402) | D (SE) | Q |
|---|---|---|---|---|---|---|
| reach (`sb1202`, carried over) | 63.95 / 64.10 | | 0 | 58.30 / 55.00 | | 0 |
| **own** | 76.75 / 77.55 | 0 | 1 | 72.80 / 71.25 | 0 | 1 |
| **all-flat** | 54.20 / 61.70 | **+19.20** (1.01) | **−0.46** | 56.35 / 51.55 | **+18.08** (1.04) | **−0.18** |
| known-flat | 60.25 / 66.40 | +13.83 (1.02) | −0.05 | 67.30 / 62.80 | +6.98 (1.00) | 0.55 |
| pred-flat | 75.60 / 74.60 | +2.05 (0.95) | 0.84 | 72.25 / 71.45 | +0.18 (0.98) | 0.99 |
| known-flat-exp | 64.15 / 66.30 | +11.92 (1.01) | 0.09 | 69.90 / 69.85 | +2.15 (1.03) | 0.86 |
| all-flat-geo | 76.70 / 78.00 | −0.20 (0.93) | 1.02 | 70.30 / 71.40 | +1.18 (0.99) | 0.92 |
| all-flat-exp | 59.35 / 63.35 | +15.80 (1.02) | −0.20 | 68.70 / 69.25 | +3.05 (1.02) | 0.80 |
| pred-stay | 71.20 / 71.30 | +5.90 (0.98) | 0.55 | 70.15 / 69.30 | +2.30 (1.01) | 0.85 |
| all-zero | 47.20 / 57.10 | +25.00 (1.03) | −0.90 | 27.45 / 23.90 | +46.35 (0.99) | −2.01 |
| null (pred share) | 74.75 / 75.85 | +1.85 (0.96) | 0.86 | 71.05 / 69.70 | +1.65 (0.99) | 0.89 |

How the ablated games end (W / L / D %, per policy): all-flat Preta 54.2 / 23.5 / 22.3 and 61.7 / 24.1 / 14.2 (own
76.8 / 13.7 / 9.6, 77.6 / 13.6 / 8.9); Hunchback 56.4 / 23.3 / 20.4 and 51.6 / 21.0 / 27.5 (own 72.8 / 18.9 / 8.3, 71.3 / 20.0 / 8.8): **the ablated
Hunchback policies mostly draw more (× 2.5–3), the Preta ones lose and draw more.** all-zero Hunchback 9401: 55 % draws.

### Context cells (P = own − reach +2.2 to +3.2 in round two)

| Cell | reach | own | all-flat: D (SE), Q | pred-stay: D (SE) | null (pred share): D (SE) |
|---|---|---|---|---|---|
| Trebuchet Desert | 75.55 | 78.75 | 73.95 / 65.25 → **+9.15** (0.98), Q −1.86 | +2.40 (0.93) | +1.85 (0.92) |
| Jenner Woodland | 77.32 | 79.53 | 79.95 / 75.55 → +1.78 (0.91), Q 0.19 | +1.58 (0.92) | +1.60 (0.91) |
| Preta Woodland | 80.95 | 83.38 | 67.05 / 64.15 → **+17.78** (0.96), Q −6.33 | +6.75 (0.89) | +1.52 (0.86) |

**The total ablation drops a pred policy below reach in a cell where the column gains almost nothing** (Preta
Woodland: −17.8 points against a column gain of +2.4; Trebuchet Desert −9.2 against +3.2). So the size of a frozen
policy's dependence on the block is not the size of what the block adds over reach: a policy trained with the block
routes through it, and a policy trained without it (reach) reaches 81 % on Preta Woodland by other means. This is the
caveat stated before the run, and it decides how step 1 can be read.

### Decision rule

- **Rule 0:** met (20 / 20 identical).
- **Step 1: "block"** by the letter — R_all = **−0.46 / −0.18** (≤ 0.5 in both cells): the frozen policies' wins run
  through the block's values. **Read with the context cells:** the same ablation costs 9–18 points where the column
  gains 2–3, so step 1 shows *dependence*, not that the block's information is the +13 / +15. Eval-only cannot
  separate "the block's information" from "training with the block"; the training arm can (Next steps).
- **Step 2: which decisions** — **Preta Desert: known** (D(known-flat) 13.83 ≥ 0.6 × 19.20; D(pred-flat) 2.05 ≤ 0.4 ×
  19.20). **Hunchback Desert: both, super-additive** (known 6.98, predicted 0.18, sum 7.2 against all 18.1): either half
  alone is nearly dispensable, both together are not — the policy reads the same thing from either half.
- **Step 3: which planes — exchange** in both cells (Preta: exp 15.80 vs geometry −0.20; Hunchback: exp 3.05 ≥ 2 × 1.18
  and ≥ 3, at the edge). On known decisions the new information carries in Preta (known-flat-exp 11.92 of known-flat
  13.83) — the two expected-damage planes, the only planes there that the reach block does not already hold; in
  Hunchback the known-half cost splits 2.15 exp / the rest geometry-plus-interaction. Hunchback's total is again
  super-additive (exp 3.05 + geometry 1.18 ≪ 18.1).
- **Step 4: predictor-free candidate — yes.** D(null) 1.85 / 1.65 ≤ 3 in both cells and step 1 is not "training".
  Variant by the rule: stay only if D(stay) ≤ D(null) + 1 — Hunchback yes (2.30 vs 2.65), **Preta no (5.90 vs 2.85)** →
  the **null predictor** (enemy at a fixed hex of its reachable set on predicted decisions). Not in the rule, read
  beside it: **pred-flat** (the predicted half flattened: no ranking across destinations on predicted decisions)
  costs 2.05 / 0.18 — as little as the null predictor. It is **not predictor-free**: each predicted decision keeps the
  mean of planes computed at the predictor's hexes (correction 2026-12-08). Of the arms run, only `null` and
  `pred-stay` are predictor-free.
- **Step 5: zero is out of distribution** — all-zero is 5.8 (Preta) and 28.3 (Hunchback) points below all-flat; the
  rule's reading uses flat. (Flat itself is an unseen pattern — every destination equal — so all-flat's cost is an
  upper bound on the information lost.)

### Predictions scored

| Prediction | Measured | Scored |
|---|---|---|
| R_all 0.2–0.6 | −0.46 / −0.18 | **missed** (lower: the ablated policies fall below reach) |
| D(known-flat) > D(pred-flat) | 13.83 > 2.05; 6.98 > 0.18 | confirmed |
| D(all-flat-exp) > D(all-flat-geo) | 15.80 > −0.20; 3.05 > 1.18 | confirmed |
| Q(pred-stay) within ±0.1 of Q(null) | 0.55 vs 0.86; 0.85 vs 0.89 | 1 of 2 (Preta: stay is worse) |
| all-zero below all-flat by > 3 | 5.8; 28.3 | confirmed |
| branch: block 55 / partial 30 / training 15 % | block (letter), with the dependence caveat | — |

## Conclusion

On the deployed sim (own games identical to round two's), the file-97 pred policies of Preta / Hunchback Desert
**depend heavily on the predicted-reply block** — flattening it on every decision costs 19.2 / 18.1 win points and
puts them below the reach policies — **but almost none of that runs through the predicted half**: replacing the
predictor's hex with a fixed one (null, 1.85 / 1.65) or flattening the predicted half altogether (pred-flat, 2.05 /
0.18) costs about two points. What the policies read is the **known-hex half** (the RL unit moves second: the planes at
the enemy's actual hex, no predictor), and in it mainly the **two expected-exchange planes** (Preta: 11.9 of 13.8; the
distance / LOS planes duplicate the reach block there and cost ~0). In Hunchback Desert the reading is redundant:
any one half or plane group can go for ≤ 7 points, all of them together cost 18.

The non-observation explanations are ruled out for these cells: reach, pred and oracle trained on the same sim
(game-hash gate), the same trainer code (all before the seeding fix), the same config except the block, the same 3M
budget and image; every pred seed is ≥ 13 points above every reach seed. The like-for-like comparator exists (the
`sb1202` runs); file 98 (`ds1206`) has no same-recipe reach run (its finished runs are `time_cost 0.2` + 6M).

What the ablation cannot say — and the context cells show why: a frozen policy's dependence on an input is not the
input's value over a policy trained without it (Preta Woodland's pred policies drop 17.8 points under the same
ablation while the column gains 2.4 over reach). Whether the known-hex exchange planes are what lifts the column +13 /
+15 above reach, rather than the predicted half doing it during training, is a training question.

What changes:

- **A predictor-free block is a candidate recipe arm** (step 4): at decision time the pred policies keep ≥ 0.84 of
  their gain with the predicted half's ranking removed (pred-flat, which still carries the predictor's level) or the
  predictor replaced by a fixed hex (null, predictor-free). The natural form is the block **on known
  decisions only** (exact exchange planes at the enemy's actual hex when the RL unit moves second; zeros when it moves
  first): rules-derived from what happened, valid against any opponent by the design rule, no per-pairing predictor,
  cheaper than the pred step (no predictor pass, no enemy pathfinder for the block). **That form has no eval
  counterpart here**: the nearest arm, all-zero, zeroes both halves and is far out of distribution (−25.0 / −46.4), and
  no predicted-only zero arm was run; for a frozen pred policy a known-only block is an unseen input, so whether it
  carries the gain is an **untested extrapolation that only training can test** (correction 2026-12-08). The
  null-predictor block is the alternative the pre-registered rule names.
- **The predictor's value is confirmed small** (pred share's ~1.7 points, here 0.2–2.1 for the predicted half),
  and the "enemy stays" guess is worse than a fixed hex on Preta (5.9 vs 1.9) and Preta Woodland (6.8 vs 1.5): a
  plausible-but-wrong hex costs more than an obviously uninformative one.
- No default, recipe, BASELINES column or design statement changed.

## Next steps

1. **Known-only exchange block, trained** (BACKLOG row "Predictor-free reply block, trained", which merges this one and pred share's "Pred column trained with no predictor"): a config key that writes the reply block only on
   known-hex decisions (a training feature, sim-first, opponent-agnostic), trained on Preta / Hunchback Desert × 2
   seeds **with a same-queue reach arm** (the `sb1202` config unchanged, 2 seeds) so the comparator shares the deploy
   and the seeded trainer; optionally the null-predictor block as a third arm. Decides whether the pred column's
   +13 / +15 is carried by information a predictor-free block has. Box, 8–12 runs at about reach cost (no predictor),
   ~12 h. Predicted: known-only recovers ≥ 0.5 of the gain (55 %).
2. **Same ablation on the oracle policies** (`reachreply-og1206`, eval-only; the switch extended to the `princess_reply_channels` block, ~30 min of evals): do the oracle policies also
   lean on the known half, or on the reply hex? If they lean on the reply hex, the oracle gap is the predicted half's
   ceiling and the known-only block would leave it on the table. Workstation, cheap; not run here (scope).
3. **A distribution-preserving ablation** (permute the block across destinations instead of flattening) to bound how
   much of all-flat's cost is the unseen all-equal pattern. Low priority: it changes the size, not the localisation.
