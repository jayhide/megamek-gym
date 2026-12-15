# Critic head probe: is global-average-pool the critic bottleneck?

> **Bottom line** — *Critic head probe* · kind `diagnostic` · verdict `rejected`
> **Q:** Is the critic's global average pool the cause of its explained-variance plateau?
> **A:** No: all head designs within about 2 R2 points offline; the plateau is transition noise (next-state input lifts R2 0.43 to 0.56). Next lever: separate critic or lower value coefficient.

Date: 2026-09-01 · Status: concluded
Git: megamek-gym `f3bd1c9` (checkpoints from the nonorm arm of the normalization experiment), megamek `—` (no Java changes)

## Hypothesis

`SpatialHierarchicalAgent` feeds the critic a global mean over the 32-channel
encoder output plus the 121 base features (`agent.py`, `get_value`). Averaging
over 272 hexes dilutes localized features (a unit-location channel contributes
~1/272), so relational information (separation, arcs, local cover) was suspected
to be unrecoverable, explaining the explained-variance plateau of 0.30–0.46 seen
on every recent CNN run. If true, a head that preserves spatial structure
(strided-conv flatten, or gathering features at the unit hexes) should predict
returns markedly better from the same inputs.

## Setup

Offline probe, no PPO training. Rollouts collected in the sim from trained
checkpoints (`latest.pt` of `cnn-vs-hunchback-nonorm-expected__669442732` and
`cnn-desert-nonorm-expected__555601805`), sampling actions as in training.
Targets: GAE returns (γ=0.9, λ=0.95, bootstrapped from the checkpoint's own
critic, i.e. what the trainer regresses on) and Monte Carlo returns (λ=1).
Held out by environment index (20% of envs) so correlated episodes never leak
across the split. Each head trains a fresh `SpatialEncoder` (same 3×conv3×3
architecture) plus a 512-512 MLP, Adam 1e-3 cosine, batch 512, 2 seeds.

Heads: base features only (no CNN); global mean pool (current); max pool;
mean+max; learned softmax attention pool; feature gather at RL hex + closest
enemy hex; gather+pool; one stride-2 conv flattened (16ch × 9×8); two stride-2
convs flattened; 1×1 conv to 4ch, fully flattened.

Datasets: Hunchback 41k samples (3.7k episodes) and 102k samples (9.2k
episodes); Desert 41k samples (3.8k episodes).

## Results

Held-out R², Hunchback 102k dataset (82k train / 20k val), 4000 steps:

| Head | Params | GAE train | GAE val | MC val |
|---|---|---|---|---|
| base only | 359k | 0.545 | 0.432 | 0.383 |
| mean pool (current) | 403k | 0.546 | 0.436 | 0.384 |
| attention pool | 403k | 0.546 | 0.438 | 0.385 |
| gather + pool | 436k | 0.562 | 0.430 | 0.375 |
| strided conv flatten | 981k | 0.575 | 0.422 | 0.376 |
| full flatten | 944k | 0.560 | 0.429 | 0.376 |
| checkpoint's own critic (2.9M samples) | — | 0.478 | 0.464 | 0.416 |

The 41k datasets show the same ordering on both maps (Hunchback val ≈ 0.40–0.42,
Desert val ≈ 0.28–0.31 on GAE targets; max pool, mean+max, gather, two-stride
variants all inside that band).

Noise ceiling (Hunchback 102k, base-feature MLP, non-terminal steps):

| Inputs | Held-out R² |
|---|---|
| s_t | 0.431 |
| s_t + r_t | 0.507 |
| s_t + s_{t+1} | 0.564 |
| s_t + s_{t+1} + r_t | 0.569 |

Training-log context: `losses/value_loss` ≈ 1.2–1.4 and `losses/policy_loss`
≈ −0.01 throughout the vs-hunchback run, with `vf_coef: 1.0` and combined
grad-norm clipping at 0.5.

## Conclusion

**Rejected.** Head architecture is not the bottleneck:

- All ten heads land within ~2 R² points on held-out data across two maps,
  two target types, and two dataset sizes. The base-only MLP ties the pooled
  critic; the 121 base features (distance, range quality both ways, LOS,
  relative elevation, round) already carry the relational information.
- The richer heads overfit more (train 0.56–0.58 vs val ≤0.43) and generalize
  worse. Strided-conv flatten, the specific proposal, was the worst head.
- Giving the model the *next* state adds 13 R² points; no feature of the
  current state can recover that. The plateau is one-step transition noise
  (dice, opponent move) compounded over the horizon, plus sample-limited
  generalization — the checkpoint's own pooled critic beats every from-scratch
  head because it saw 2.9M samples.

Caveat: an offline probe cannot capture how a different head would reshape the
shared encoder under joint PPO training. A null result this consistent is
unlikely to reverse, but the shared-encoder interaction is itself the next
question (below).

## Next steps

- Separate critic (base-feature MLP; encoder receives policy/entropy gradients
  only) or a lower `vf_coef`. The value gradient dominates the shared encoder
  and the critic doesn't use what it shapes. Judge on win rate / entropy / KL,
  not explained variance. Tracked in [BACKLOG.md](DIRECTIONS.md).
- If a head swap is ever wanted anyway, attention pool is the cheapest and
  never scored below mean pool; avoid the flatten variants.
- `tools/analysis/diagnose_features.py` predates the current observation layout (14-channel
  name list, γ default 0.99, random split that leaks across episodes); the
  probe script used here (scratch, not checked in) is the better base if a
  durable tool is wanted.
