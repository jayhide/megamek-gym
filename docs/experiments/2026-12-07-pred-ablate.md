# What carries the pred column's gain: the predicted-reply block ablated in frozen pred policies

Date: 2026-12-07 · Status: in progress (entry written before the measurement)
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
  oracle's moves-second planes, no predictor. Here planes 0 / 1 equal reach channels 1 / 3 exactly (min = max range,
  LOS fraction 0 / 1 over a one-hex set); **only the two expected-damage planes are new information.**

## Method: an eval-only ablation switch

New config keys (sim, eval configs only; `train_ppo.py` refuses them):

- `predicted_reply_ablate: none | predicted | known | all` — which decisions are ablated (by the block's own
  classification above; default `none`, bit-identical).
- `predicted_reply_ablate_kind: flat | zero | stay` —
  - `flat`: each ablated plane takes, at every destination hex, its mean over this observation's destination hexes
    (the ranking information removed, the level kept in distribution);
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

(after the measurement)

## Results

## Conclusion

## Next steps
