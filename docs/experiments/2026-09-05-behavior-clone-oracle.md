# Behavior-clone the search oracle: optimizer gap or encoding gap?

Date: 2026-09-05 · Status: in-progress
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

## Conclusion

_pending — next round with a confirmed-regret label rule (label = best hex only
when rescored best − rescored agent ≥ threshold, else the agent's own hex,
optionally regret-weighted), same three arms, same data and evaluation. If the
fine-tune arm then clears 77 the optimizer-gap reading stands; if it stays flat
after the label fix, run the learning curve on the 400-game dataset before
calling it an encoding gap._

## Conclusion

_pending_

## Next steps

- If optimizer gap: expert iteration — oracle-label the clone's own
  trajectory (`--drive agent --save-obs`), aggregate, re-clone; then decide
  whether to resume PPO from the clone (critic needs re-fitting) or keep
  iterating supervised.
- If encoding gap: benchmark and build the Princess-reply per-destination
  feature (backlog).
- Either way: the desert hill (7,2) stalemate breaker is an independent ~1 pt.
