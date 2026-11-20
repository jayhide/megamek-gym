# Oracle hex with ghosted facing / movement, eval-only (Preta vs Hunchback, Woodland)

Date: 2026-11-20 · Status: in-progress
Git: megamek-gym `6a483b2`, megamek `840699c` (no Java changes)

## Hypothesis

The predicted-reply channels sit at 50.0 ± 1.2 greedy against a reach + oracle-reply ceiling of
56.1 ± 1.2 ([2026-11-11](2026-11-11-predicted-reply-channels.md)), and hedging the predicted hex
bought nothing ([distribution entry](2026-11-11-pred-reply-distribution.md)). That entry left two
readings of the remaining 6.1 points:

- **hex** — the predictor names the wrong enemy hex on ~30 % of chosen destinations, in a way
  only a better predictor fixes;
- **facing / movement** — the oracle takes the enemy's facing and movement state from Princess's
  path, the predicted-reply block guesses both (facing toward the candidate, cheapest move to the
  hex), and both feed the two exchange planes.

The backlog row proposed a training arm (oracle hex, ghosted facing / movement, 3 seeds, ~11 h).
Two cheaper checks came first.

**Precheck (local, no training).** 30 greedy games of `cnn-preta-hb-reachreply__9501`, both
blocks computed side by side on every RL-moves-first decision (490 decisions, 30,897 candidate
hexes; distance and LOS planes are identical by construction):

| | Enemy facing same | `exp_to_rl` differs | mean abs diff (damage) | ≥ 2 damage | zero ↔ non-zero | `exp_to_opp` differs |
|---|---|---|---|---|---|---|
| all candidates with LOS | 56.8 % | 8.7 % | 0.34 (oracle mean 7.93) | 6.6 % | 0.4 % | 0.4 % |
| chosen destination | 53.0 % | 11.4 % | 0.26 (oracle mean 0.76) | 4.2 % | 3.6 % | 0.4 % |

The ghost's facing is wrong almost half the time, but torso twist hides it: the damage-to-me plane
moves on ~1 candidate in 11, always upward (the ghost faces the candidate, so it can always
shoot), and the damage-to-enemy plane essentially never. Against that the predictor's hex is wrong
on ~30 % of chosen destinations. One thing in the table argues the other way: the oracle policy
chooses hexes where the Hunchback's expected damage is 0.76 against 7.93 over all candidates — it
is reading exactly the plane the ghost perturbs, and on 3.6 % of its decisions (about one per
game) the ghost turns a "she cannot shoot me here" hex into one where she can.

**Prediction: the hex reading.** The facing / movement guess costs the oracle-trained policy
≤ 2 points, and the predicted-reply policy gains most of the gap when its hex is corrected. A
training arm whose predicted result is "no change" is not an experiment, so the row is run as two
eval-only arms on the existing checkpoints, and training is queued only if they disagree with
the prediction:

- **ghost** — the three ceiling checkpoints (`cnn-preta-hb-reachreply__950{1,2,3}`, 56.1) read
  `princess_reply_ghost` planes: Princess's hex, the ghost's facing / movement. The policy was
  trained on exact planes, so any drop is an *upper bound* on what a policy trained on the ghosted
  planes would lose (it could re-adapt; it could not do worse than ignore the difference).
- **oraclehex** — the three predicted-reply checkpoints (`cnn-preta-hb-pred__950{1,2,3}`, 50.0)
  get `predicted_reply_oracle_hex`: the block a perfect predictor would produce (Princess's hex,
  the same ghost rule they trained with). The policy trained with a 70 %-accurate block, so any
  gain is a *lower bound* on what a policy trained with a better predictor would gain.

Decision rule, on 2 × 1,000 deterministic greedy episodes per checkpoint (eval seeds 1 and 2, the
same episode streams as the 2026-11-11 records, so each eval is paired with its baseline):

1. **ghost ≥ 54.5 with every checkpoint ≥ 53.0** → the facing / movement guess is not where the
   ceiling's margin is; facing reading rejected, no training arm, no facing head.
   **ghost ≤ 52.0** → the oracle-trained policy depends on the exact exchange planes; that is
   either information or train / eval mismatch, and the 3-seed training arm (reach + reply +
   ghost) is then the experiment that separates them. In between: report as inconclusive and
   queue the training arm only if oraclehex is also short.
2. **oraclehex ≥ 53.0 (half the gap) with every checkpoint above its own baseline** → the hex
   is the margin and the existing policies can already use a better one: next is predictor
   accuracy (self-consistent / joint predictor row). **oraclehex ≤ 51.0** with ghost high → the
   predicted-reply policies have learned to discount the block, so a better predictor only pays
   after retraining; the self-consistent predictor experiment must retrain the policy, not swap
   the predictor under a frozen one.
3. **Controls.** `reachreply__9501` and `pred__9501` at eval seed 1 with no `--config` must
   reproduce their 2026-11-11 records (55.0 and 50.5) on the current code; a difference means the
   code drifted and the paired comparison is against the re-run, not the old record.

Both flags are opponent-specific diagnostics (they read Princess's reply) and never training
defaults; what they decide is the order of the opponent-agnostic predictor follow-ups.

## Setup

- Code: `princess_reply_ghost` (`megamek_gym/sim/reply.py`, `predict_replies(..., ghost=True)`)
  and `predicted_reply_oracle_hex` (`megamek_gym/sim/env.py`); tests in
  `tests/test_reply.py::TestGhostVariant` and `tests/test_pred_reply.py::TestOracleHex` (the
  ghost block equals the predicted-reply derivation at Princess's hex; the oracle-hex block equals
  `compute_pred_replies` under a perfect predictor).
- Configs: `configs/oracle_ghost/reachreply_ghost_eval.yaml` (the reachreply config +
  `princess_reply_ghost: true`), `configs/oracle_ghost/pred_oraclehex_eval.yaml` (the pred config
  + `predicted_reply_oracle_hex: true`); both set `cover_requires_los: false`, the reward the
  checkpoints trained with (affects the reported return only).
- Queue: `configs/queue_oracle_ghost.yaml` — 14 `kind: eval` entries (6 ghost, 6 oraclehex, 2
  controls), 1,000 deterministic episodes each. No training.
- Baselines: ceiling `cnn-preta-hb-reachreply__950{1,2,3}` 56.1 ± 1.2 (55.0 / 54.7 · 55.7 / 57.9 ·
  56.8 / 56.3); argmax `cnn-preta-hb-pred__950{1,2,3}` 50.0 ± 1.2 (50.5 / 48.8 · 51.5 / 50.9 ·
  50.3 / 48.3); reach on 42.7 ± 1.4.
- Local smoke: 40 episodes of each arm on the seed-9501 checkpoints ran clean (24 / 3 / 13 and
  22 / 3 / 15).

## Runs

Launched 2026-11-20 06:40 UTC on the box as inbox file `98-oracle-ghost.yaml`
(queue `queue__20261120_064031`, 8 lanes, 14 evals; the six ghost evals and the first two
oraclehex evals started at once).

## Results

## Conclusion

## Next steps
