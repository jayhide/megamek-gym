# What the oracle policies read in their reply block: known half or Princess's reply?

Date: 2026-12-09 · Status: **in progress — design committed before any ablated eval**
Git: megamek-gym branch `oracle-ablate` off master `8f905d8` (an eval-only diagnostic switch
`princess_reply_ablate` in the env, `tools/analysis/pred_ablate.py --block oracle`, tests, this entry; no change to
the agent, the trainer, the reward or any block with the switch off); megamek unchanged (no Java). Workstation, sim
only, clean worktree, compiled pathfinder built for the worktree, ≤ 8 processes.

## Question

BACKLOG row "Ablation of the oracle policies' reply block" (proposed by [pred ablate](2026-12-07-pred-ablate.md),
next step 2). The frozen predicted-reply policies of round two lean on the **known half** of their block (the
planes at the enemy's actual hex when the RL unit moves second), mostly its expected-exchange planes, and hardly on
the predicted half. The oracle policies (`princess_reply_channels`, `reachreply-og1206`) see on the pending half
Princess's actual reply, exact. **Which half do the frozen oracle policies lean on, and how much of the oracle's
gain over reach sits in each?**

Why now: the box experiment [known reply](2026-12-08-known-reply.md) trains a predictor-free block that is exact on
known decisions and empty (`kzero`) or "enemy stays" (`kstayflag`) on pending ones. Whether such a block can, in
principle, reach the oracle column depends on how much the oracle's level needs the reply on pending decisions.

## What the oracle block holds (megamek_gym/sim/reply.py `predict_replies`)

Four planes at every RL destination hex (distance / 20, LOS, expected damage enemy → RL / 20, RL → enemy / 20).
Class (`Reply.predicted`): **pending** ("predicted") when the RL unit moves first and the enemy can move —
Princess's own reply to that destination, her hex, facing and movement; **known** otherwise — the planes at the
enemy's actual hex, which are exactly the known-reply / predicted-reply blocks' known entries (pinned below).

## Method: the eval-only switch extended to the oracle block

New config keys (sim, eval configs only; `train_ppo.py` refuses them; `eval.py` refuses to write an ablated record
into the run's `evals/`; the record carries `princess_reply_ablation`, and `run_records.is_altered_eval` keeps it out
of every own-eval table): `princess_reply_ablate: none | predicted | known | all`,
`princess_reply_ablate_kind: flat | zero | stay`, `princess_reply_ablate_planes`. Same function as
`predicted_reply_ablate` (`pred_reply.ablate_pred_replies`), applied to the oracle's entries in
`MegaMekSimEnv._reply_features`, by the oracle's own class. `none` (default) changes nothing (game-hash gate,
tests).

Two arms are **exactly the known-reply training arms' inputs** (tests, lockstep): on pending decisions `pred-zero`
writes what `kzero` sees, `pred-stay` what `kstayflag` sees without its class plane; on known decisions the
unablated oracle block is the known-reply block. The channel order differs (oracle block before the reach block,
known-reply block after it); the information is the same, and the class plane is redundant (on known decisions the
reach block's min range = max range).

**What this makes the two arms (the reading this entry relies on):** a frozen oracle policy played with `pred-stay`
(or `pred-zero`) is a policy that reads only the `kstayflag` (or `kzero`) information. Its score is therefore an
**existence proof**: a policy with that predictor-free input can score at least that much. It is a lower bound,
not the ceiling (a policy trained on the input can do better; a frozen one is pushed off its training
distribution). The flat arms measure **dependence** (which half the policy reads), not value — the pred-ablate
caveat: there the same flattening put pred policies 17.8 points below their own score in a cell where the column
gains 2.4.

## Arms

Policies: `cnn-mir-{preta,hbk}-desert-reachreply-og1206__940{1,2}` (`checkpoints/latest.pt`, update 616, trained on
deploy `330b77e`), eval seeds 1 and 2, greedy (`eval.py --deterministic --cuda false`, own config + the arm's keys),
records with `--out` under `runs/analysis/oracle_ablate_1209/`.

| Arm | ablate / kind / planes | Question |
|---|---|---|
| **own** | none | validity: games identical to the stored own-eval records (step 0) |
| **all-flat** | all / flat / 0–3 | the block's whole decision-time content |
| **known-flat** | known / flat / 0–3 | the known half |
| **pred-flat** | predicted / flat / 0–3 | the pending half (Princess's reply; flat keeps its mean level, so not reply-free) |
| **pred-flat-exp** | predicted / flat / 2, 3 | the reply's exchange planes alone |
| **pred-stay** | predicted / stay / 0–3 | pending half = "enemy stays": the `kstayflag` input (reply-free) |
| **pred-zero** | predicted / zero / 0–3 | pending half empty: the `kzero` input (reply-free; out of distribution for the policy: an all-zero destination never occurs in training — the control for "pushed off its distribution") |

Context arms (only if time allows, not read by the rule): the same arms on Trebuchet Desert's oracle policies.

**Game count (fixed by cost, before any ablated result):** 1,000 games per policy × eval seed if the own
reproduction evals (1,000 games, 8 at once) take ≤ 25 min wall each; otherwise 500. 4 policies × 6 ablated arms × 2
seeds = 48 evals. Standard errors: a cell's paired difference of two arms (2 policies × 2 seeds pooled) has SE
≈ 1.0 point at 1,000 games (pred ablate's measured 0.93–1.04) and ≈ 1.4 at 500; a single arm's cell win rate
≈ 0.65 / 0.9 points.

## Reference numbers (carried over, stored records)

| Cell | reach R (`sb1202`, 9401 / 9402) | pred P (`pred-og1206`) | oracle O (`reachreply-og1206`, 9401 / 9402) | G = O − R | O − P |
|---|---|---|---|---|---|
| Preta Desert | 63.95 / 64.10 → 64.03 | 77.15 | 79.30 / 80.60 → 79.95 | 15.93 | 2.80 |
| Hunchback Desert | 58.30 / 55.00 → 56.65 | 72.03 | 76.95 / 77.60 → 77.28 | 20.63 | 5.25 |

(per policy: the two eval seeds' 1,000-game records pooled; reach / pred / oracle trained on the same sim, trainer
and budget: pred ablate "Non-observation explanations").

## Hypothesis and prediction

The oracle policy saw an exact reply on every pending decision during training, unlike the pred policy (right
55–70 %), so it should lean on the pending half more than the pred policies did (they: 0.2–2.1 points), but the
known half's exchange planes are the same exact information the pred policies leaned on.

| Quantity | Prediction | Confidence |
|---|---|---|
| D(pred-flat) > 3 in both cells | yes | 60 % |
| D(known-flat) > D(pred-flat) in both cells | yes | 50 % |
| S(pred-stay) ≥ P − 1 in both cells (reply-free input reaches the pred column's level) | yes | 45 % |
| S(pred-stay) ≥ O − 3 in both cells | yes | 25 % |
| D(pred-zero) − D(pred-stay) > 3 in ≥ 1 cell | yes | 60 % |
| step-2 branch | in reach 25 %, pred level 40 %, reply needed 35 % | — |

## Decision rule

Per policy and arm: the two eval seeds pooled. Per cell and arm: mean of the two policies, S(arm). D(arm) = O − S
(O measured here), Q(arm) = (S − R) / G. "Both cells" = Preta and Hunchback Desert.

0. **Validity.** Every own record (4 policies × 2 eval seeds) identical game for game (result, length, return) to
   the stored own-eval record of the same seed (`pred_ablate.py same --run-evals`). Otherwise the evals run on a
   tree at `330b77e` with the switch cherry-picked, and the difference is reported.
1. **Which half the policies read (dependence).** pending if D(pred-flat) ≥ 0.6·D(all-flat) and
   D(known-flat) ≤ 0.4·D(all-flat) in both cells; known symmetrically; else both (D(known-flat) + D(pred-flat) vs
   D(all-flat) reported: super- or sub-additive). Within the pending half: exchange if D(pred-flat-exp) ≥
   0.6·D(pred-flat).
2. **Predictor-free existence bound** (the reading for the known-reply experiment). B = max(S(pred-stay),
   S(pred-zero)) per cell (both arms are reply-free inputs of a known-reply arm):
   - **in reach**: B ≥ O − 3 in both cells → the oracle policies keep their level with a reply-free pending half: a
     known-reply input suffices for the oracle column's score at decision time; the known-reply arms can in
     principle match the oracle (training decides whether they do).
   - **pred level**: B ≥ P − 1 in both cells but not in reach → reply-free inputs carry the pred column's level;
     the oracle − pred gap (2.8 / 5.3) is the part the frozen policies take from the reply hex.
   - **reply needed**: B < P − 1 in both cells → the frozen oracle policies need the reply on pending decisions for
     even the pred level; eval-only then gives only a lower bound (B − R of G) for a predictor-free block, and the
     known-reply result reads on its own.
   - **mixed**: otherwise, per cell.
3. **Gap split (reported).** Shares of G: D(pred-flat) / G and D(known-flat) / G; Q(pred-stay), Q(pred-zero).
4. **Control.** If D(pred-zero) − D(pred-stay) > 3 in a cell, pred-zero is read there as partly out of
   distribution (its low score says the frozen policy breaks on an unseen block, not that `kzero`'s information is
   short); B then is S(pred-stay) for the in-distribution reading, and the rule's B as defined is kept.
5. **Always reported:** per policy and arm W / L / D and W − L; the share of pending decisions (from a separate
   count of the own games); every prediction scored.

## Runs

(after the design commit)

## Results

## Conclusion

## Next steps
