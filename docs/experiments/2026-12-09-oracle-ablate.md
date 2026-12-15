# What the oracle policies read in their reply block: known half or Princess's reply?

> **Bottom line** — *Oracle policies' reply block ablated* · kind `diagnostic` · verdict `measured`
> **Q:** Which half of the reply oracle block do the frozen Preta / Hunchback Desert oracle policies read, and how much gain survives a reply-free pending half?
> **A:** The reply is needed: with the pending half reply-free they keep at most 0.47 / 0.42 of their gain over reach (71.5 / 65.4 %, below predicted reply's 77.2 / 72.0), a lower bound for the predictor-free arms.

Date: 2026-12-09 · Status: **concluded 2026-12-09 — "reply needed" (step 2) in both cells: with a reply-free pending
half (the `kzero` / `kstayflag` inputs) the frozen oracle policies keep at best 0.47 / 0.42 of their gain over reach
(71.5 / 65.4 win %), below the pred column (77.2 / 72.0); they lean on the known half (Preta) or on both halves
equally (Hunchback); a lower bound only for the known-reply arms** (design committed `73c8d6c` before any ablated
eval)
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

Workstation, 2026-12-09 01:01–02:51 PST, `tools/analysis/pred_ablate.py run --block oracle --workers 8` from the clean
worktree at `73c8d6c` (branch `oracle-ablate` off master `8f905d8`), CPU (`--cuda false`, `MEGAMEK_TORCH_THREADS=1`),
compiled pathfinder (fingerprint `f57cc0dd3a1bc2bc`, `MEGAMEK_EXPECT_COMPILED_PATHFIND=1`). **56 / 56 evals ok**
(8 own + 48 ablated), 56,000 greedy games; game count 1,000 per policy × eval seed (the own evals took 3.5 min
(Hunchback) and ~19 min (Preta) wall at 8 at once: the ≤ 25 min branch). Records:
`runs/analysis/oracle_ablate_1209/main/records/<cell>__<seed>__<arm>__seed<s>.json` (each ablated record names its
`princess_reply_ablation`), table `runs/analysis/oracle_ablate_1209/report.md` / `report.json`, arm configs under
`main/configs/`. Game-hash gate with the switch in the tree (off): `game_hashes.json` 296 games and
`game_hashes_long.json` 64 games **IDENTICAL** (compiled; game and reward digests).

**Step 0 (validity): met.** All 8 own records are **identical game for game** (result, length, return) to the
stored own-eval records of the same eval seed in each run's `evals/` (deploy `330b77e`; `pred_ablate.py same
--run-evals`: 8 / 8). Master's tree plays these checkpoints as their deploy did; no evaluation at `330b77e` needed.

Decision classes: pending decisions are **0.465** (Preta 9402) and **0.490** (Hunchback 9401) of all decisions
(own greedy games, env seeds 1,001–1,150, the class from the game's facts; scratch counter, the two other policies'
counts lost to an output-file name clash and not rerun) — about half, as for the pred policies (0.47–0.50).

## Results

All measured here except R and P (carried over, stored records). Per cell: the two policies' means, each policy
its two eval seeds pooled (2,000 games). D = O − S in win points with its paired SE over the cell's 4,000 games
(same seeds); Q = (S − R) / G; G = O − R = 15.93 (Preta), 20.63 (Hunchback).

| Arm | Preta Desert S (9401 / 9402) | D (SE) | Q | Hunchback Desert S (9401 / 9402) | D (SE) | Q |
|---|---|---|---|---|---|---|
| reach R (`sb1202`, carried over) | 63.95 / 64.10 | | 0 | 58.30 / 55.00 | | 0 |
| pred P (`pred-og1206`, carried over) | 76.75 / 77.55 | | 0.82 | 72.80 / 71.25 | | 0.75 |
| **own O** | 79.30 / 80.60 | 0 | 1 | 76.95 / 77.60 | 0 | 1 |
| all-flat | 57.00 / 53.45 | **+24.73** (1.01) | −0.55 | 57.95 / 59.25 | **+18.68** (1.01) | 0.09 |
| known-flat | 66.15 / 61.85 | **+15.95** (0.99) | −0.00 | 67.85 / 69.30 | +8.70 (0.98) | 0.58 |
| pred-flat | 75.85 / 74.70 | +4.67 (0.93) | 0.71 | 68.45 / 67.50 | **+9.30** (0.97) | 0.55 |
| pred-flat-exp | 73.70 / 76.95 | +4.62 (0.93) | 0.71 | 68.40 / 69.55 | +8.30 (0.97) | 0.60 |
| **pred-stay** (`kstayflag` input) | 63.85 / 63.80 | **+16.12** (0.99) | −0.01 | 64.20 / 66.50 | **+11.92** (0.97) | 0.42 |
| **pred-zero** (`kzero` input) | 73.30 / 69.70 | +8.45 (0.96) | 0.47 | 52.75 / 60.00 | **+20.90** (1.02) | −0.01 |

W − L (own → arm, cell means): Preta 69.2 → all-flat 16.0, known-flat 36.9, pred-flat 57.2, pred-flat-exp 61.1,
pred-stay 32.7, pred-zero 49.3; Hunchback 60.5 → 23.6, 44.8, 40.0, 42.7, 36.1, 16.5. The ablations turn wins into
losses, not draws (draw share 4–11 % in every arm; per policy W / L / D in `report.md`).

Context arms (Trebuchet Desert): not run.

### Decision rule

- **Step 0:** met (8 / 8 identical).
- **Step 1: which half.** Preta Desert: **known** (D(known-flat) 15.95 ≥ 0.6 × 24.73; D(pred-flat) 4.67 ≤ 0.4 ×
  24.73). Hunchback Desert: **both**, additive (known 8.70 + pending 9.30 = 18.0 against all 18.68). Not the same in
  both cells → by the rule **both**. Within the pending half: **exchange** in both cells (D(pred-flat-exp) 4.62 of
  4.67; 8.30 of 9.30).
- **Step 2: predictor-free existence bound — "reply needed" in both cells.** B = max(S(pred-stay), S(pred-zero)) =
  71.50 (Preta, zero) / 65.35 (Hunchback, stay), below P − 1 = 76.15 / 71.03 (and below O − 3 = 76.95 / 74.28).
- **Step 3: gap split.** Share of G lost with the half flattened: known 1.00 / 0.42, pending 0.29 / 0.45. Retained
  with a reply-free pending half: Q(pred-zero) 0.47 / −0.01, Q(pred-stay) −0.01 / 0.42 — the best reply-free input
  keeps 0.47 / 0.42 of G (+7.5 / +8.7 points over reach).
- **Step 4: control.** D(pred-zero) − D(pred-stay) = +8.97 (SE 1.10) in Hunchback → pred-zero partly out of
  distribution there; B there = S(pred-stay) = 65.35, unchanged. In Preta the order is the other way (stay 7.67
  (SE 1.04) *below* zero): the plausible-but-wrong "enemy stays" exchange costs the frozen policy more than an empty
  block. Neither substitute is uniformly in distribution: an exact-reply policy takes the stay planes at their word.

### Predictions scored

| Prediction | Measured | Scored |
|---|---|---|
| D(pred-flat) > 3 in both cells | 4.67; 9.30 | confirmed |
| D(known-flat) > D(pred-flat) in both cells | 15.95 > 4.67; 8.70 < 9.30 (within SE) | 1 of 2 — missed |
| S(pred-stay) ≥ P − 1 in both cells | 63.83 vs 76.15; 65.35 vs 71.03 | missed |
| S(pred-stay) ≥ O − 3 in both cells | no | not predicted (25 %): correct direction |
| D(pred-zero) − D(pred-stay) > 3 in ≥ 1 cell | Hunchback 8.97 | confirmed |
| branch: in reach 25 / pred level 40 / reply needed 35 % | reply needed | the 35 % branch |

## Conclusion

The frozen oracle policies of Preta / Hunchback Desert **depend on their block about as much as the pred policies
depend on theirs** (all-flat −24.7 / −18.7, below reach), but unlike the pred policies (pending half 2.1 / 0.2)
they **also read Princess's reply on pending decisions**: flattening it costs 4.7 / 9.3 points, almost all of it its
two expected-exchange planes. Where the dependence sits differs by cell: Preta reads mostly the known half (the same
known-hex exchange planes the pred policies read), Hunchback both halves equally.

Replaced by either predictor-free input of the known-reply arms (`kzero`'s empty pending half, `kstayflag`'s
"enemy stays" planes), the frozen oracle policies keep at best **0.47 (Preta) / 0.42 (Hunchback) of their gain over
reach** — 71.5 / 65.4 % against reach 64.0 / 56.7, pred 77.2 / 72.0, oracle 80.0 / 77.3. And no single substitute
works for both: the empty block is the better one for Preta, "enemy stays" for Hunchback, and the other costs as
much as flattening the whole block.

What this implies for reading the known-reply box experiment (stated, not concluded about it):

- The eval-only route gives only a **lower bound** for a predictor-free block: a policy reading the `kzero` /
  `kstayflag` information can score at least 71.5 / 65.4 % in these cells. That bound is below the pred column,
  so the frozen oracle policies do not show that a predictor-free input suffices for the pred level, let alone the
  oracle's; whether training gets there is exactly what the box arms measure, and this result neither predicts
  their success nor rules it out.
- The oracle − pred gap (2.8 / 5.3) and the pending-half dependence (4.7 / 9.3) are the same size: if `kzero` /
  `kstayflag` land at the pred column, the remaining distance to the oracle is plausibly the reply's information on
  pending decisions; if they land well below pred, the predicted half did work during training (as pred ablate's
  caveat allowed).
- The "enemy stays" fill is not a neutral stand-in for a policy that learned on exact replies (Preta: −16.1 points,
  worse than empty). A policy *trained* on it with the class plane (`kstayflag`) can learn to discount it; a frozen
  one cannot, so this arm says nothing against `kstayflag`.

No default, recipe, BASELINES column or design statement changed.

## Next steps

1. **Read the known-reply box arms against this bound** (director, at that close-out, minutes): S(kzero),
   S(kstayflag) vs B (71.5 / 65.4), P (77.2 / 72.0) and O (80.0 / 77.3) per cell.
2. **Oracle policies with the learned predictor's hex** (eval-only, proposed BACKLOG row): the oracle policies
   played with the round-two predictor's block on pending decisions (the reply planes at the predictor's argmax hex,
   ghosted as the pred block does). Measures how much of the oracle's pending-half dependence a learned predictor
   recovers for a policy trained on exact replies — the oracle-side mirror of `predicted_reply_oracle_hex`.
   Workstation, a switch variant + ~2 h of evals.
3. Trebuchet Desert context arms (not run; low priority: the rule reads the two known-reply cells only).
