# Behavior-clone the search oracle: optimizer gap or encoding gap?

> **Bottom line** — *Behaviour-clone the search oracle* · kind `experiment` · verdict `rejected`
> **Q:** Is the search oracle's 10-point desert headroom an optimizer gap (a clone matches the oracle) or an encoding gap?
> **A:** No clone beats its source at 2,000 seeded episodes (70.5 to 74.1 vs 72.5); an earlier +8.2 was unseeded-eval noise, now fixed. The oracle's ceiling is a search-time effect.

Date: 2026-09-05 · Status: **concluded 2026-10-22 — rejected** (no arm beats the source at 2,000 seeded episodes; the phase-2 +8 was unseeded-eval noise)
Git: megamek-gym `46d655e` (tooling added on top — exact hash in each run's `run.json`), megamek `—` (no Java changes)

## Hypothesis

The [search oracle](2026-09-03-search-oracle.md) leaves 10–20 win-rate points
on the table for the trained CNN policy (desert 9201: greedy 67 → oracle-drive
87; vs-Hunchback: 50 → 70; desert 9202: 74.5 → 84). The gap is diffuse hex
choice among similar hexes, the oracle's hex usually sits inside the policy's
own top-k (median rank 3), and no recipe lever moved it (normalization,
`vf_coef`, shaping variants, `gamma`). Two explanations remain:

- **Optimizer gap.** The observation already distinguishes the oracle's hex;
  PPO cannot resolve 2–5 pt P(win) differences from one noisy return per state
  (critic EV ≈ 0.4). A clone trained on the oracle's low-variance labels from
  the *same observations* should then recover most of the headroom.
- **Encoding gap.** The hexes the oracle prefers are indistinguishable in the
  observation (e.g. they differ only through Princess's deterministic reply).
  Then no amount of supervised signal on the current inputs closes the gap and
  the Princess-reply feature row in the backlog is the next step.

Behavior cloning separates them: train the destination head (and shared
encoder) toward the oracle's chosen hex on oracle-labelled decisions, from the
agent's own observations, and measure the clone's greedy win rate.

**Pre-registered decision rule** (desert 9201; greedy baseline 67.0,
oracle-drive 87.0, headroom 20; 300-episode greedy evals, SE ≈ 2.7):

- Fine-tuned clone ≥ **77** (≥ half the headroom, ≈ 3 SE above baseline) ⇒
  optimizer gap; the encoding suffices. Expert iteration is the route forward.
- Fine-tuned clone ≤ **72** *and* the learning curve (100 → 400 training games)
  is flat *and* held-out `top1_legal` has plateaued ⇒ encoding gap.
- Otherwise inconclusive: more data before concluding.
- The head-only arm (33 parameters on the frozen encoder) at ≥ 77 is the
  strongest possible "the information is already there" result. The fresh-init
  arm landing below fine-tune on the same data is expected (2–6k samples for
  an encoder from scratch) and is not by itself evidence of an encoding gap.

Secondary reads: `bc/val_top1_legal` and `bc/val_regret_proxy` on held-out
games (labels are noisy — values are quantised to 1/32 and 34–49% of decisions
tie at the maximum — so agreement is a training diagnostic, not the verdict);
`search_oracle.py --drive agent` on the clone gives its remaining summed
per-game regret (source: 0.104 on desert 9201).

**Label rule caveat (found during implementation).** The oracle rescores only
the best and agent candidates. A "rescored where present, else initial" label
demotes the best below still-optimistic runners-up on 61–67% of decisions
(hex differs on 54–63%). The label is therefore the recorded `best_cand`
(argmax of initial values, ties → earlier candidate) — the action oracle-drive
actually played to reach 87%. `--label-rule mixed` exists to measure the
alternative, not to train on.

**State-distribution caveat.** Oracle-drive rows are on-oracle states,
agent-drive rows on-policy states; the clone visits neither exactly. The
primary arm trains on both desert-9201 files (DAgger-lite). Seed-9202 labels
are values under a different continuation policy — extra data only, out of
the primary arm. The proper loop (expert iteration, out of scope here) is
`search_oracle.py --checkpoint <clone> --drive agent --save-obs` → aggregate →
`train_bc.py` again.

## Setup

- Tooling (this commit): `oracle_replay.py` (deterministic replay of recorded
  oracle games → `oracle_<ts>_obs.npz`, verified decision by decision),
  `search_oracle.py --save-obs`, `megamek_gym/bc.py` (datasets, split by live
  game seed, candidate-renormalised CE, metrics), `train_bc.py`. See
  `docs/training.md`, "Behavior cloning from the search oracle".
- Source checkpoint: `runs/cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt`
  (2.9M steps, `vf_coef: 0.25`, `normalize_obs: false`).
- Data, phase 1: the two existing desert-9201 oracle records (agent-drive
  `oracle_20260903_213430`, oracle-drive `oracle_20260903_224436`; 2,117
  decisions / 100 game starts under master seed 1), observations rebuilt by
  replay on 2026-09-05 with zero mismatches (~10 s per record on 10 workers).
  15% held out by game → 1,775 train / 342 val rows (84 / 16 games).
- Loss: candidate-renormalised CE toward `best_cand`; facing/mode/target
  heads and critic frozen (fresh arm also clones facing at the target hex).
- Arms: fine-tune (`--train dest`, lr 1e-4), head-only (`--train head`, lr
  1e-3), fresh (`--init fresh --train dest`, lr 3e-4). Early stopping on
  held-out CE, patience 15.
- Evaluation: `eval.py --deterministic --num-episodes 300 --seed 1` on each
  clone; compare with baseline 67.0 (100 ep; 74.5 on seed 9202) and
  oracle-drive 87.0.

Commands:

```bash
# A. observations for the existing records (done 2026-09-05, zero mismatches)
poetry run python oracle_replay.py --workers 10 \
  runs/cnn-desert-vf025__9201__20260902_013523/oracle/oracle_20260903_213430.json \
  runs/cnn-desert-vf025__9201__20260902_013523/oracle/oracle_20260903_224436.json \
  runs/cnn-desert-vf025__9202__20260902_053755/oracle/oracle_20260904_202137.json \
  runs/cnn-hb-vf025__9201__20260902_000849/oracle/oracle_20260904_172717.json \
  runs/cnn-hb-vf025__9201__20260902_000849/oracle/oracle_20260904_184731.json

# B. first clones on desert 9201
CK=runs/cnn-desert-vf025__9201__20260902_013523/checkpoints/latest.pt
DATA='runs/cnn-desert-vf025__9201__20260902_013523/oracle/oracle_*_obs.npz'
poetry run python train_bc.py --checkpoint $CK --data $DATA --init checkpoint --train dest --lr 1e-4 --exp-name bc-desert-ft
poetry run python train_bc.py --checkpoint $CK --data $DATA --init checkpoint --train head --lr 1e-3 --exp-name bc-desert-head
poetry run python train_bc.py --checkpoint $CK --data $DATA --init fresh      --train dest --lr 3e-4 --exp-name bc-desert-fresh
for arm in ft head fresh; do
  poetry run python eval.py --checkpoint runs/bc-desert-${arm}__1__*/checkpoints/latest.pt \
    --deterministic --num-episodes 300 --seed 1 --label "bc $arm"
done
# optional: remaining regret of a clone (compare summed per-game regret with the source's 0.104)
poetry run python search_oracle.py --checkpoint runs/bc-desert-ft__1__*/checkpoints/latest.pt \
  --drive agent --num-games 100 --workers 12 --seed 1

# C. larger oracle-drive dataset (~2.5 h on 12 workers) + learning curve
poetry run python search_oracle.py --checkpoint $CK --num-games 400 --drive oracle --save-obs --no-facing-alts \
  --k 8 --n-random 4 --rollouts 32 --workers 12 --seed 2 --label "bc data oracle-drive seed2"
for n in 50 100 200; do
  poetry run python train_bc.py --checkpoint $CK --data $DATA --max-train-games $n --exp-name bc-desert-ft-g$n
done
poetry run python train_bc.py --checkpoint $CK --data $DATA --exp-name bc-desert-ft-all

# D. vs-Hunchback replication (cnn-hb-vf025__9201: 2,357 decisions; baseline 50–52, oracle 70)
```

Smoke (3 epochs on the phase-1 data, scratch dir, not a result): epoch 0 of
the fine-tune reproduces the source agent (`agree_agent` 1.0, `top1_cand`
0.40 = the fraction of decisions where the agent's hex already was the
oracle's, matching the oracle experiment's 40–46%); the source agent's proxy
regret is 0.05 train / 0.06 val. `eval.py` and `search_oracle.py` both load
the clone checkpoint.

## Runs

Phase 1 (2026-09-05): three arms on the two desert-9201 records (1,775 train /
342 val rows, 84 / 16 games), `best_cand` labels, candidate-renormalised CE.
Greedy eval 300 episodes, `--seed 1`, so all four evals share the same 300
game starts and the deltas below are paired.

| Arm | Run | Best epoch | Val CE (epoch 0 → best) | Val top-1 vs label (epoch 0 → best) | Agree w/ source | Greedy win % | W/L/D | Paired Δ vs source |
|---|---|---|---|---|---|---|---|---|
| Source checkpoint | `cnn-desert-vf025__9201` | — | 2.400 | 0.398 | 1.00 | **68.3** | 205/89/6 | — |
| Head-only (`--train head`, lr 1e-3) | `bc-desert-head__1__20260905_122504` | 28 / 43 | 2.400 → 2.068 | 0.398 → 0.363 | 0.87 | **73.0** | 219/73/8 | **+4.7 ± 3.6** |
| Fine-tune (`--train dest`, lr 1e-4) | `bc-desert-ft__1__20260905_122456` | 11 / 26 | 2.400 → 2.070 | 0.398 → 0.333 | 0.77 | **64.0** | 192/75/33 | −4.3 ± 3.9 |
| Fresh (`--init fresh`, lr 3e-4) | `bc-desert-fresh__1__20260905_122512` | 21 / 36 | 2.383 → 2.186 | 0.061 → 0.246 | 0.51 | **50.0** | 150/97/53 | −18.3 ± 4.1 |

Eval records: `evals/eval_20260907_*.json` in each run dir (source: `cnn-desert-vf025__9201/evals/eval_20260907_*`, label "bc baseline 300"; the ft eval is `eval_20260905_122550`).

Phase 2 (2026-10-21): `--label-rule confirmed` — the oracle's hex is the label
only where rescored best − rescored agent ≥ `--label-threshold`, else the
agent's own hex. Same data, split, arms and 300-game paired greedy eval as
phase 1 (`--seed 1`, so every Δ below is paired against the same source eval,
68.3). Label counts on the 1,775 training rows: 256 overrides at threshold
0.1, 103 at 0.2, 42 at 0.3 (estimated precision 0.44 / 0.63 / 0.94 from the
count of equally large *negative* rescored regrets). Fresh-init arm dropped:
with 85% "stay" labels it can only re-learn the source from 1.8k samples.

| Arm | Threshold | BC seed | Best epoch | Val top-1 vs label | Agree w/ source | Greedy win % | W/L/D | Paired Δ vs source |
|---|---|---|---|---|---|---|---|---|
| Fine-tune (`--train dest`, lr 1e-4) | 0.1 | 1 | 18 | 0.749 | 0.90 | **76.0** | 228/67/5 | +7.7 ± 3.7 |
| Fine-tune | 0.1 | 2 | 18 | 0.757 | 0.91 | **77.3** | 232/63/5 | +9.0 ± 3.5 |
| Fine-tune | 0.1 | 3 | 21 | 0.751 | 0.90 | **76.3** | 229/69/2 | +8.0 ± 3.7 |
| Fine-tune | 0.2 | 1 | 26 | 0.880 | 0.93 | 72.7 | 218/81/1 | +4.3 ± 3.8 |
| Fine-tune | 0.3 | 1 | 26 | 0.898 | 0.92 | 73.0 | 219/73/8 | +4.7 ± 3.8 |
| Head-only (`--train head`, lr 1e-3) | 0.1 | 1 | 9 | 0.822 | 0.98 | 75.3 | 226/71/3 | +7.0 ± 3.7 |
| Head-only | 0.1 | 2 | 9 | 0.822 | 0.98 | 70.7 | 212/80/8 | +2.3 ± 3.7 |
| Head-only | 0.1 | 3 | 9 | 0.819 | 0.98 | 68.3 | 205/88/7 | +0.0 ± 3.9 |
| Head-only | 0.2 | 1 | 52 | 0.927 | 0.98 | 69.7 | 209/83/8 | +1.3 ± 3.9 |
| Head-only | 0.3 | 1 | 79 | 0.968 | 0.99 | 67.7 | 203/91/6 | −0.7 ± 3.8 |
| Fine-tune, 25 train games | 0.1 | 1 | 9 | 0.737 | 0.89 | 56.0 | 168/81/51 | −12.3 ± 3.9 |
| Fine-tune, 50 train games | 0.1 | 1 | 12 | 0.746 | 0.89 | 58.3 | 175/76/49 | −10.0 ± 3.9 |

Pooled over the three BC seeds: fine-tune 0.1 **76.6 ± 0.7** (paired Δ
**+8.2 ± 2.1**), head-only 0.1 71.4 ± 3.6 (paired Δ +3.1 ± 2.2). Run dirs
`runs/bc-desert-conf0{1,2,3}-{ft,head}__{1,2,3}__20261021_17*` and
`bc-desert-conf01-ft-g{25,50}__1__*`, eval records `evals/eval_20261021_17*`.

Phase 2b (2026-10-21, data run): 400 oracle-drive games on the source
checkpoint (`oracle_20261021_212823`, master seed 2, `--no-facing-alts`,
32 rollouts, rescore on; 4,872 decisions, 35 s each, ~47 h CPU / ~4 h on 12
workers). **Live oracle-drive 315 / 81 / 4 = 78.8%** — the 87% that set the
20-point headroom was a 100-game draw 2.4 SE above this. Combined data 6,989
rows / 500 games; 15% held out by game → 5,867 train / 1,122 val rows
(420 / 80 games). All arms fine-tune (`--train dest`, lr 1e-4), confirmed
labels, same 300-game paired eval.

| Data | Threshold | BC seed | Train rows / games | Confirmed labels (train) | Best epoch | Val top-1 | Agree w/ source | Greedy win % | W/L/D | Paired Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| all 500 games | 0.1 | 1 | 5,867 / 420 | 724 | 37 | 0.799 | 0.90 | 73.7 | 221/68/11 | +5.3 ± 3.7 |
| all 500 games | 0.1 | 2 | 5,867 / 420 | 724 | 37 | 0.805 | 0.91 | 75.7 | 227/67/6 | +7.3 ± 3.8 |
| all 500 games | 0.1 | 3 | 5,867 / 420 | 724 | 31 | 0.803 | 0.91 | 69.3 | 208/88/4 | +1.0 ± 3.8 |
| all, 100 train games | 0.1 | 1 | 1,476 / 100 | 184 | 22 | 0.781 | 0.88 | 73.0 | 219/77/4 | +4.7 ± 3.6 |
| all, 200 train games | 0.1 | 1 | 2,806 / 200 | 367 | 34 | 0.776 | 0.88 | 69.3 | 208/85/7 | +1.0 ± 3.8 |
| all, 300 train games | 0.1 | 1 | 4,160 / 300 | 522 | 28 | 0.787 | 0.89 | 69.0 | 207/92/1 | +0.7 ± 3.8 |
| all 500 games | 0.2 | 1 | 5,867 / 420 | 226 | 37 | 0.895 | 0.92 | 71.7 | 215/81/4 | +3.3 ± 3.7 |
| new 400-game file only | 0.1 | 1 | 4,092 / 336 | 468 | 41 | 0.813 | 0.91 | 71.7 | 215/84/1 | +3.3 ± 3.8 |
| phase-1 agent-drive file only | 0.1 | 1 | 893 / 84 | 149 | 41 | 0.732 | 0.86 | 67.0 | 201/75/24 | −1.3 ± 3.9 |
| phase-1 agent-drive file only | 0.1 | 2 | 893 / 84 | 149 | 36 | 0.738 | 0.87 | 73.3 | 220/78/2 | +5.0 ± 3.8 |
| phase-1 agent-drive file only | 0.1 | 3 | 893 / 84 | 149 | 46 | 0.732 | 0.86 | 73.0 | 219/74/7 | +4.7 ± 3.9 |
| phase-1 agent-drive file only | 0.2 | 1 | 893 / 84 | 71 | 32 | 0.846 | 0.91 | 67.7 | 203/83/14 | −0.7 ± 3.8 |

Pooled: all-data 0.1 **72.9 ± 3.3** (paired +4.5 ± 2.2); agent-drive-only
0.1 71.1 ± 3.6 (+2.8 ± 2.2). For reference the phase-2 clone on the two
phase-1 files (84 games) was 76.6 ± 0.7. Run dirs
`runs/bc-desert-conf0{1,2}-ft-{all,agentdrive,new400,g100,g200,g300}__*__20261021_23*`.

Per-file label audit (rescored regret, overrides at ≥ t vs equally large
negatives; the excess is the net count of genuine improvements):

| File | Drive | Games | Mean rescored regret | ≥ 0.1 / ≤ −0.1 | Net / game | ≥ 0.2 / ≤ −0.2 | Net / game |
|---|---|---|---|---|---|---|---|
| `oracle_20260903_213430` | agent | 100 | +0.040 | 178 / 84 | 0.94 | 81 / 22 | 0.59 |
| `oracle_20260903_224436` | oracle | 100 | +0.010 | 142 / 94 | 0.48 | 40 / 23 | 0.17 |
| `oracle_20261021_212823` | oracle | 400 | +0.005 | 548 / 483 | 0.16 | 136 / 107 | 0.07 |

## Results

**Formally inconclusive under the pre-registered rule** (fine-tune 64.0 is
below the 72 threshold, but the 100 → 400-game learning-curve condition has
not been run). The curves and the label audit below say the limiting factor
is the labels, not the amount of data, so the data run is deferred until the
label rule is fixed.

**Cross-entropy fell while the argmax got worse.** In the fine-tune, held-out
CE improved 2.40 → 2.07 while top-1 agreement with the label fell monotonically
from the source agent's 0.40 to 0.30 and agreement with the source fell 1.00 →
0.72; train CE kept falling to 1.87 after held-out CE plateaued (epoch ~11).
CE is minimised by matching the *label frequency*, so a network trained on
noisy labels learns to spread probability over the noise; the argmax then
drifts. Greedy play of the flattened distribution stalls: draws 6 → 33 (fresh:
53, plus 11% of its argmax picks on hexes the oracle never scored).

**Label audit (both desert-9201 files).** Ties at the maximum initial value
break toward the earlier candidate, and candidate 0 is always the agent, so
22–24% of all decisions carry a "stay" label by index rule rather than
evidence. Of the ~70% of decisions whose label is another hex, about half have
*rescored* regret ≤ 0 — after fresh rollouts the alternative is no better than
the agent's hex (best-of-17 winner's curse on the initial values). Confirmed
improvements (rescored best − rescored agent ≥ 0.1, about one rollout SE) exist
on 178 / 1042 agent-drive and 142 / 1075 oracle-drive decisions — ~15%. That
15% is the entire signal; the rest is noise that cross-entropy faithfully
learns.

**Head-only is the only arm that improved**, +4.7 ± 3.6 on paired game
starts (1.3 SE, suggestive not proven). Its 33 parameters on a frozen encoder
cannot memorise 1,775 decisions, so the noise averages out and the informative
15% nudges the ranking while keeping 87% agreement with the source. The fresh
arm's collapse (50.0) is expected for a from-scratch encoder on 84 games and
carries no information about the encoding.

### Phase 2: confirmed-regret labels

**The label rule was the problem.** With the same 1,775 training rows, the
fine-tune goes from −4.3 (phase 1, `best_cand`) to **+8.2 ± 2.1** (pooled
over three BC seeds, 76.0 / 77.3 / 76.3 — seed spread 0.7, so the training
seed is not a factor). Draws stay at 2–5 instead of phase 1's 33: the clone
plays the source's game with ~10% of its hexes changed. 76.6 sits on the
pre-registered 77 bar (≥ half the 20-point headroom) and ~4 SE above the
source.

**Not an encoding gap.** The encoding-gap verdict required a flat learning
curve, and the curve is anything but: 25 games → 56.0, 50 → 58.3, 84 → 76.6.
The information the oracle uses is in the observation and the network can
extract it given enough confirmed labels.

**Label volume beats label purity.** Threshold 0.1 (256 overrides, ~44%
estimated precision) beats 0.2 and 0.3 (103 / 42 overrides at ~63% / ~94%
precision) by 3–4 points on a single seed. Noisy-but-many confirmed labels
average out in the encoder; the purer sets leave too few examples to move
it. 0.1 (about one rollout SE) stays the default.

**The frozen encoder is not enough.** Head-only pooled +3.1 ± 2.2, and its
three seeds (75.3 / 70.7 / 68.3) have *identical* validation metrics (agree
0.98, top-1 0.82): these are near-identical policies, so the 7-point spread
is eval noise. Phase 1's head-only +4.7 was that noise. The ~8 points come
from adapting the encoder; the oracle's preference is not linearly readable
from the source's hex features.

**Fine-tuning is fragile at low data.** At 25–50 training games the
fine-tune falls *below* the source with ~50 draws — the same stall signature
as the phase-1 fine-tune — while its validation CE and top-1 look fine.
Held-out CE is not a safe model-selection criterion for this loss; the
greedy eval is the only verdict, and more data is what cures the drift.

**Eval noise lesson.** A paired 300-game greedy eval has SE ≈ 3.7 even
with shared game starts (dice and Princess diverge immediately). Read
single-eval differences under ~7 points as noise; use three BC seeds (or
900 games) before concluding.

### Phase 2b: five times the data did not help

**The learning curve is flat from 100 to 420 games** (73.0 / 69.3 / 69.0 /
72.9 ± 3.3) and the all-data clone is *below* the 84-game phase-2 clone
(76.6 ± 0.7). Training on the new 400-game file alone gives 71.7; raising
the threshold to 0.2 on all data gives 71.7. Nothing in phase 2b beats 76.

**The new data carries almost no label signal.** On the 400 oracle-drive
games the rescored regret is +0.005 on average and the confirmed overrides
at 0.1 (548) are nearly matched by equally large negative regrets (483):
about 65 genuine improvements in 4,872 decisions, 0.16 per game, buried in
~480 false ones. The phase-1 agent-drive file has six times that per game
(0.94) and the phase-1 oracle-drive file three times (0.48). Oracle-driven
trajectories visit states the oracle already steered into, where the
agent's own choice is usually fine; the oracle's corrections live on the
*agent's* trajectory. The 400-game run was the wrong drive for data.

**Rollout noise is the binding constraint, not volume.** With 32 rollouts
per candidate and values around 0.73, one rescored value has SE ≈ 0.08 and
the best − agent difference SE ≈ 0.11, so threshold 0.1 is one SE and the
label precision is 44% on the phase-1 data and ~12% on the new file. The
clone's quality tracks the net-true-label density of its data, not the row
count.

**Agent-drive alone is not enough either.** 67.0 / 73.3 / 73.0 (one seed
stalled: 24 draws) on 84 games — 149 confirmed labels is too few for the
encoder to move safely, and the phase-1 oracle-drive file's 142 labels were
pulling in the same direction when the two were combined (76.6).

**The headroom was smaller than measured.** Oracle-drive over 400 games
wins 78.8%, not 87 (100 games, SE 3.4). Against the source's 68–70 that is
~10 points, and the best clone (76.6) already recovers most of it; the
typical confirmed-label clone (~72–73) recovers about half.

### Phase 3: sharper labels, agent-drive data — and the +8 does not replicate

**Data.** `search_oracle.py --rescore-rollouts 128` (added 2026-10-22) on
the best phase-2 clone, agent-drive, 200 games / 2,130 decisions, seed 3,
44 s per decision on 12 workers (`runs/bc-desert-conf01-ft__2__20261021_171815/oracle/oracle_20261022_195101*`).
Live greedy win rate 68.5% (137/59/4). Mean rescored regret +0.012
(initial +0.083), 8.5% of decisions above 0.1.

Label audit across every BC file (rescored best − agent; net = above − below
the threshold, precision = 1 − below/above):

| file | drive | rescore M | rows | sd(rr) | ≥0.1 / ≤−0.1 | net per game | precision | ≥0.2 / ≤−0.2 | net per game | precision |
|---|---|---|---|---|---|---|---|---|---|---|
| phase 1, source | agent | 32 | 1042 | 0.182 | 178 / 84 | 0.94 | 0.53 | 81 / 22 | 0.59 | 0.73 |
| phase 1, source | oracle | 32 | 1075 | 0.095 | 142 / 94 | 0.48 | 0.34 | 40 / 23 | 0.17 | 0.43 |
| phase 2b, source | oracle | 32 | 4872 | 0.094 | 548 / 483 | 0.16 | 0.12 | 136 / 107 | 0.07 | 0.21 |
| phase 3, clone | agent | 128 | 2130 | 0.076 | 182 / 77 | 0.53 | 0.58 | 54 / 8 | 0.23 | 0.85 |

The sharper rescoring does what it was meant to: sd of the rescored
difference falls from 0.18 to 0.08 and the 0.2 threshold is now 85%
precise (46 net labels in 200 games). The 0.1 threshold still yields
~105 net-true labels against ~77 false ones.

**The clone is not better than its source.** While the data ran, the
clone's live rate (68.5) sat 9 points under its recorded greedy eval
(77.3), so the eval was re-run. Every `eval.py` result before 2026-10-22
was **unseeded**: `--seed` seeded torch/numpy only, and the sim env's
game and deployment RNGs were constructed from OS entropy, so two
"paired" 300-episode evals were independent draws with SE ≈ 2.5 each
(fixed the same day: `eval.py` now seeds the env's episode stream, with a
reproducibility test). Fresh evals, greedy, desert mirror:

| checkpoint | 2026-10-21 (unseeded, GPU) | CPU s2 / s3, 200 ep | GPU, 300 ep | seeded CPU s1 / s2, 300 ep | pooled |
|---|---|---|---|---|---|
| source `cnn-desert-vf025__9201` | 68.3 | 73.5 / 71.5 | 76.7 | 75.3 / 70.0 | **72.6** (1,600 ep) |
| clone `bc-desert-conf01-ft__2` | 77.3 | 71.0 / 74.0 | 70.3 | 69.7 / 74.0 | **72.3** (1,800 ep, incl. the 200 oracle live games at 68.5) |

Seeded pairs (same deployment + dice stream, 300 episodes): seed 1 clone
69.7 vs source 75.3, seed 2 clone 74.0 vs source 70.0; outcomes agree on
only 60–65% of episodes because trajectories diverge at the first
decision, so pairing buys almost nothing (paired SE ≈ 2.5 on 300
episodes, same as unpaired). Pooled difference clone − source =
−0.3 ± 1.7.

So the phase-2 "+8.2 ± 2.1" was a false positive: six to eight unseeded
300-episode draws, with the best clone selected on the same noisy
measurement. Phase 2b's ~72–73 clones, read then as "no better than
phase 2", were in fact at the level everything is at. The same caveat
applies to every greedy-eval comparison in this log before 2026-10-22
(see `docs/training.md`): differences under ~5 points between two
300-episode evals were never significant.

**Phase 3 fine-tunes (2026-10-22).** Six arms on the phase-3 file alone:
`--label-rule confirmed` at threshold 0.1 (`bc-p3-conf01-ft`, 1,845 /
285 train/val rows, ~90 confirmed) and 0.2 (`bc-p3-conf02-ft`, ~54
confirmed), three BC seeds each, fine-tuning the phase-2 clone. Each
checkpoint evaluated greedily on 1,000 seeded episodes at seeds 1 and 2
(`eval.py --deterministic --cuda false`), the same 2,000 games for every
row (SE ≈ 1.0 per row):

| checkpoint | seed 1 | seed 2 | pooled | draws / 2,000 |
|---|---|---|---|---|
| source `cnn-desert-vf025__9201` | 73.3 | 71.6 | **72.5** | 39 |
| phase-2 clone `bc-desert-conf01-ft__2` | 71.3 | 72.2 | 71.8 | 40 |
| `bc-p3-conf01-ft__1` | 73.6 | 72.2 | 72.9 | 80 |
| `bc-p3-conf01-ft__2` | 70.9 | 70.1 | 70.5 | 67 |
| `bc-p3-conf01-ft__3` | 71.0 | 70.8 | 70.9 | 72 |
| `bc-p3-conf02-ft__1` | 73.2 | 74.9 | 74.1 | 32 |
| `bc-p3-conf02-ft__2` | 71.7 | 71.7 | 71.7 | 40 |
| `bc-p3-conf02-ft__3` | 74.0 | 71.1 | 72.6 | 32 |

Arm means: threshold 0.1 → 71.4 (−1.1 vs source, and twice the draws:
the noisier labels push the policy toward hedging), threshold 0.2 →
72.8 (+0.3). The best single checkpoint (74.1) is 1.6 points over the
source, within 1.2 SE of a difference and the maximum of six draws.
Nothing here is distinguishable from the source.

## Conclusion

**Rejected: behavior cloning the 1-ply oracle does not move the greedy
win rate.** Across three phases — best-cand labels, confirmed-regret
labels at 32 rollouts, and confirmed-regret labels at 128 rescoring
rollouts on on-policy data — no checkpoint beats the source once evals
are seeded and pooled to 2,000 episodes: source 72.5, phase-2 clone
71.8, phase-3 arms 70.5–74.1 (means 71.4 and 72.8). The phase-2
conclusion below was drawn from unseeded 300-episode evals and is
retracted. The label-quality mechanism was real (phase 3's labels are
85% precise at threshold 0.2) but it did not matter: the oracle's
corrections are ~0.5 net-true per game, worth ~0.01 win probability
each, and cloning them into the dest head changes the policy on a few
percent of decisions without a measurable effect on outcomes. The
oracle-drive ceiling (78.8 over 400 games on the source) is ~6 points
above the source's true 72.5, not ~10, and that headroom comes from
re-searching every decision with 32 rollouts, which a one-shot policy
does not inherit from ~100 labels. Any future comparison on this matchup
needs ≥ 1,000 seeded greedy episodes per checkpoint (SE ≈ 1.4).

*Written 2026-10-21, before the eval fix — kept for the record:*
**Optimizer gap, mostly closed; the remaining lever is label quality, not
data volume.** Confirmed-regret labels fix phase 1's failure: the fine-tune
goes from −4.3 to +8.2 ± 2.1 on the same 84 games (76.6 ± 0.7 over three BC
seeds), and the 25 → 84-game learning curve (56 → 77) rules out the
encoding-gap branch — the network extracts what the oracle uses once the
labels are clean. But adding 400 oracle-drive games left the clone at
72.9 ± 3.3 with a flat 100 → 420-game curve, because those games carry
~0.16 genuine improvements per game against ~1.2 false confirmations: with
32 rollouts the per-decision label is one SE from noise, and oracle-driven
states are the wrong place to look for corrections to the agent.

Two corrections to the plan: the oracle's ceiling on this matchup is
~79 (400 games), not 87, so the total headroom was ~10 points and the best
clone has most of it; and the next data must be **agent-drive** (on-policy
states, 3–6× the signal per game) with **more rescoring rollouts** so a
0.1 difference is 2–3 SE rather than one.

Tooling: `--label-rule confirmed` / `--label-threshold` in `train_bc.py`
(`BCDataset.rescored_regret()` / `confirmed_mask()` in `megamek_gym/bc.py`),
label audit stored in the checkpoint's `bc.label_audit`. Default label rule
left at `best_cand` for backward compatibility; `confirmed` 0.1 is the rule
to use. Best clone to build on: `runs/bc-desert-conf01-ft__2__20261021_171815`
(77.3, phase-1 files, threshold 0.1).

## Next steps

- **BC line closed.** Do not spend more oracle hours on desert-mirror BC
  data; the remaining ~6 points there are a search-time effect.
- **Keep the tooling**: the oracle + `--rescore-rollouts` + `oracle_replay`
  + `train_bc.py` stack is the right instrument for a matchup with real
  per-decision regret. Preta vs Hunchback had none either (regret 0 under
  cap25). A matchup with firing control (weapon / target choice) is where
  per-decision regret should be large enough to clone.
- Candidate obs-side lever if desert movement is revisited: the
  Princess-reply per-destination feature (backlog), which distils the
  first rollout step into the observation instead of into labels.
- Independent ~1 pt: the desert hill (7,2) stalemate breaker.
