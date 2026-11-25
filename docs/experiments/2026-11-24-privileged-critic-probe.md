# Privileged critic: offline precheck (Preta vs Hunchback, Woodland)

Date: 2026-11-24 · Status: in-progress
Git: megamek-gym `f1765d4` + the probe tool, megamek `06515dd384` (no Java changes)

## Hypothesis

Backlog row "Privileged critic (reply channels for the value head only)": the actor keeps the
opponent-agnostic observation (reach + predicted-reply channels, 50.0 ± 1.2 greedy), the value
head also sees `princess_reply_channels` during training and is discarded afterwards. The row
proposed 3 training seeds against 50.0 with a bar of +2.5.

A privileged critic can reach the actor only one way: a better baseline, hence a lower-variance
advantage. That requires the privileged input to **explain return variance the actor's
observation does not**. This is checkable without training a policy, and one free reading already
exists: the reach + oracle-reply runs (`cnn-preta-hb-reachreply__950{1,2,3}`, 56.1 greedy), whose
critic sees the reply planes through the shared encoder, end training at explained variance
0.590 / 0.582 / 0.588 and value loss 0.152 / 0.165 / 0.157, against 0.582 / 0.579 / 0.568 and
0.153 / 0.158 / 0.161 for the predicted-reply runs (last 10 % of updates). A +0.01 difference,
confounded by the different policies and by the critic's mean pool, which dilutes per-destination
planes. The earlier critic probe ([2026-09-01](2026-09-01-critic-head-probe.md)) found the value
plateau is transition noise (dice, the opponent's move) and that no head design moves it.

**Predicted outcome: no gain.** The reply planes describe the consequence of each *candidate*
destination; V(s) does not know which one is taken, and what they add about the state is small
next to the dice. So by the project's cheapest-diagnostic rule the training arm is downgraded to
an offline probe, and training is queued only if the probe says the planes carry value signal.

**Probe.** Sampled play (the training distribution) with the three `cnn-preta-hb-pred__950{1,2,3}`
checkpoints, 500 games each. Per decision: the observation, the four reply planes computed for
the same state (`reply.predict_replies`, as the oracle runs see them), the reward, the
checkpoint's value. Fresh critics (`SpatialEncoder` + 512-512 MLP, as the agent's) are fitted on
70 % of the games with and without the planes as four extra board channels, epoch chosen on 15 %,
reported on the last 15 % (split by game). Two heads: the agent's mean pool, and mean + max pool
so a per-destination plane is not diluted. Two targets: the trainer's own (GAE(0.95) advantage +
the checkpoint's value) and the Monte Carlo return, both at `gamma` 0.9. Two fit seeds.

Positive control: the observation plus the step's *own reward* as an input (one round of
hindsight; +0.08 R² on the vs-Hunchback set in the 2026-09-01 probe). It shows the probe can see
an informative extra input and bounds what any privileged fact about the coming round can add.

**Decision rule** (Δ = held-out R² of the best privileged head − best actor-input head, per
target; a Δ cuts the advantage's variance by about Δ / (1 − R²)):

| Outcome | Verdict |
|---|---|
| Δ < 0.02 on both targets | row rejected without training (< ~5 % of advantage variance) |
| Δ ≥ 0.05 on either target | implement the split observation path, 3 seeds on the pred recipe vs 50.0 ± 1.2, bar +2.5 |
| in between | inconclusive; the training arm is the user's call |
| control Δ < 0.03 | probe insensitive, result void |

## Setup

- Tool: `tools/analysis/privileged_critic_probe.py` (`collect` / `fit`); workstation, no box time.
- Checkpoints: `runs/cnn-preta-hb-pred__950{1,2,3}__20261111_*/checkpoints/latest.pt`
  (`configs/pred_preta_s{1,2,3}.yaml`), sampled actions, seeds 700000 + game id.
- Data and fit record: `runs/analysis/privileged_critic/` (gitignored).
- Baseline for any training arm: pred 50.0 ± 1.2, oracle on the same layout 56.1 ± 1.2
  ([2026-11-11](2026-11-11-predicted-reply-channels.md)).

## Runs

## Results

## Conclusion

## Next steps
